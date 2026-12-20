from abc import ABC, abstractmethod
import threading

import torch
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from .config import RERANK_TOP_N, cleanup_vram, get_device, get_preferred_dtype


def _as_query_text(query_chunk: Document | str) -> str:
    return query_chunk if isinstance(query_chunk, str) else query_chunk.page_content


def _with_rerank_score(candidate: Document, score: float) -> Document:
    return Document(
        id=candidate.id,
        page_content=candidate.page_content,
        metadata={**candidate.metadata, "rerank_score": float(score)},
    )


class BaseReranker(ABC):
    """Abstract base class for candidate document rerankers."""

    def __init__(self, top_n: int = RERANK_TOP_N) -> None:
        self.top_n = int(top_n)
        self._lock = threading.Lock()

    def _resolve_top_n(self, top_n: int | None) -> int:
        return self.top_n if top_n is None else int(top_n)

    @abstractmethod
    def rerank(
        self,
        query: Document | str,
        candidates: list[Document],
        top_n: int | None = None,
    ) -> list[Document]:
        """Score and return the top_n most relevant candidates."""

    def unload(self) -> None:
        """Release loaded model weights and free device memory."""
        cleanup_vram()


class BgeReranker(BaseReranker):
    """Pointwise cross-encoder reranker backed by BAAI/bge-reranker-v2-m3."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        top_n: int = RERANK_TOP_N,
        batch_size: int = 32,
    ) -> None:
        super().__init__(top_n=top_n)
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: CrossEncoder | None = None

    def _get_model(self) -> CrossEncoder:
        if self._model is None:
            device = get_device()
            self._model = CrossEncoder(
                self.model_name,
                device=str(device),
            )
        return self._model

    def rerank(
        self,
        query: Document | str,
        candidates: list[Document],
        top_n: int | None = None,
    ) -> list[Document]:
        limit = self._resolve_top_n(top_n)
        if not candidates or limit <= 0:
            return []

        query_text = _as_query_text(query)
        pairs = [(query_text, cand.page_content) for cand in candidates]
        with self._lock:
            scores = self._get_model().predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )

        scored_docs = [
            _with_rerank_score(cand, float(score))
            for cand, score in zip(candidates, scores, strict=True)
        ]
        scored_docs.sort(key=lambda d: d.metadata["rerank_score"], reverse=True)
        return scored_docs[:limit]

    def unload(self) -> None:
        with self._lock:
            model = self._model
            self._model = None
        cleanup_vram(model)


class QwenReranker(BaseReranker):
    """Pointwise causal-LM yes/no logit reranker backed by Qwen3-Reranker."""

    _PREFIX = (
        "<|im_start|>system\n"
        "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
        'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    )
    _SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-4B",
        top_n: int = RERANK_TOP_N,
        max_length: int = 8192,
        instruction: str = "Given an XML chunk from File A, retrieve the matching XML chunk from File B.",
    ) -> None:
        super().__init__(top_n=top_n)
        self.model_name = model_name
        self.max_length = max_length
        self.instruction = instruction
        self._tokenizer: AutoTokenizer | None = None
        self._model: AutoModelForCausalLM | None = None
        self._device: torch.device | None = None

    def _get_model(self) -> tuple[AutoTokenizer, AutoModelForCausalLM, torch.device]:
        if self._model is None or self._tokenizer is None or self._device is None:
            device = get_device()
            dtype = get_preferred_dtype(device)
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=dtype if device.type != "cpu" else "auto",
            )
            model.to(device)
            model.eval()
            self._tokenizer = tokenizer
            self._model = model
            self._device = device
        return self._tokenizer, self._model, self._device

    def rerank(
        self,
        query: Document | str,
        candidates: list[Document],
        top_n: int | None = None,
    ) -> list[Document]:
        limit = self._resolve_top_n(top_n)
        if not candidates or limit <= 0:
            return []

        query_text = _as_query_text(query)
        scored_docs = []

        with self._lock:
            tokenizer, model, device = self._get_model()
            no_id = tokenizer.convert_tokens_to_ids("no")
            yes_id = tokenizer.convert_tokens_to_ids("yes")

            with torch.no_grad():
                for cand in candidates:
                    prompt = (
                        f"{self._PREFIX}<Instruct>: {self.instruction}\n"
                        f"<Query>: {query_text}\n"
                        f"<Document>: {cand.page_content}{self._SUFFIX}"
                    )
                    inputs = tokenizer(
                        prompt,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    ).to(device)

                    logits = model(**inputs).logits[0, -1, [no_id, yes_id]]
                    score = torch.nn.functional.log_softmax(logits, dim=0)[1].exp().item()
                    scored_docs.append(_with_rerank_score(cand, score))

        scored_docs.sort(key=lambda d: d.metadata["rerank_score"], reverse=True)
        return scored_docs[:limit]

    def unload(self) -> None:
        with self._lock:
            model = self._model
            tokenizer = self._tokenizer
            self._model = None
            self._tokenizer = None
            self._device = None
        del tokenizer
        cleanup_vram(model)


class JinaReranker(BaseReranker):
    """Listwise reranker backed by jinaai/jina-reranker-v3.5."""

    def __init__(
        self,
        model_name: str = "jinaai/jina-reranker-v3.5",
        top_n: int = RERANK_TOP_N,
    ) -> None:
        super().__init__(top_n=top_n)
        self.model_name = model_name
        self._model: AutoModel | None = None
        self._device: torch.device | None = None

    def _get_model(self) -> tuple[AutoModel, torch.device]:
        if self._model is None or self._device is None:
            device = get_device()
            dtype = get_preferred_dtype(device)
            model = AutoModel.from_pretrained(
                self.model_name,
                dtype=dtype if device.type != "cpu" else "auto",
                trust_remote_code=True,
            )
            model.to(device)
            model.eval()
            self._model = model
            self._device = device
        return self._model, self._device

    def rerank(
        self,
        query: Document | str,
        candidates: list[Document],
        top_n: int | None = None,
    ) -> list[Document]:
        limit = self._resolve_top_n(top_n)
        if not candidates or limit <= 0:
            return []

        query_text = _as_query_text(query)
        with self._lock:
            model, _ = self._get_model()
            with torch.no_grad():
                ranked_items = model.rerank(
                    query=query_text,
                    documents=[cand.page_content for cand in candidates],
                    top_n=min(limit, len(candidates)),
                )

        return [
            _with_rerank_score(candidates[int(item["index"])], float(item["relevance_score"]))
            for item in ranked_items
        ]

    def unload(self) -> None:
        with self._lock:
            model = self._model
            self._model = None
            self._device = None
        cleanup_vram(model)

