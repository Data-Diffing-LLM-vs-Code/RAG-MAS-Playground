from abc import ABC, abstractmethod
import threading

import torch
from FlagEmbedding import BGEM3FlagModel
from fastembed import SparseTextEmbedding
from qdrant_client import models
from sentence_transformers import SentenceTransformer

from .config import cleanup_vram, get_device, get_preferred_dtype


def _to_sparse_vector(sparse_item) -> models.SparseVector:
    if isinstance(sparse_item, models.SparseVector):
        return sparse_item
    if isinstance(sparse_item, dict):
        return models.SparseVector(
            indices=[int(k) for k in sparse_item.keys()],
            values=[float(v) for v in sparse_item.values()],
        )
    return models.SparseVector(
        indices=sparse_item.indices.tolist(),
        values=sparse_item.values.tolist(),
    )


def _to_dense_vectors(dense_arr) -> list[list[float]]:
    return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in dense_arr]


class BaseEncoder(ABC):
    """Abstract base class for dense + sparse hybrid text encoders."""

    sparse_idf: bool = False

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimensionality of dense vectors produced by this encoder."""

    @abstractmethod
    def encode_documents(
        self,
        texts: list[str],
    ) -> tuple[list[list[float]], list[models.SparseVector]]:
        """Encode document texts into (dense_vectors, sparse_vectors)."""

    @abstractmethod
    def encode_query(
        self,
        query: str,
    ) -> tuple[list[float], models.SparseVector]:
        """Encode a single query string into (dense_vector, sparse_vector)."""

    def unload(self) -> None:
        """Release loaded models and free device memory."""
        cleanup_vram()


class BgeM3Encoder(BaseEncoder):
    """Hybrid dense + learned-lexical encoder backed by BAAI/bge-m3."""

    sparse_idf = False
    _dim = 1024

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        batch_size: int = 32,
        max_length: int = 8192,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self._model: BGEM3FlagModel | None = None
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        return self._dim

    def _get_model(self) -> BGEM3FlagModel:
        if self._model is None:
            device = get_device()
            dtype = get_preferred_dtype(device)
            self._model = BGEM3FlagModel(
                self.model_name,
                use_fp16=(dtype == torch.float16),
                use_bf16=(dtype == torch.bfloat16),
                devices=str(device),
            )
        return self._model

    def encode_documents(
        self,
        texts: list[str],
    ) -> tuple[list[list[float]], list[models.SparseVector]]:
        if not texts:
            return [], []

        with self._lock:
            embeddings = self._get_model().encode(
                texts,
                batch_size=self.batch_size,
                max_length=self.max_length,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )
        return (
            _to_dense_vectors(embeddings["dense_vecs"]),
            [_to_sparse_vector(item) for item in embeddings["lexical_weights"]],
        )

    def encode_query(
        self,
        query: str,
    ) -> tuple[list[float], models.SparseVector]:
        dense_vecs, sparse_vecs = self.encode_documents([query])
        return dense_vecs[0], sparse_vecs[0]

    def unload(self) -> None:
        with self._lock:
            model = self._model
            self._model = None
        cleanup_vram(model)


class SentenceTransformerBm25Encoder(BaseEncoder):
    """Hybrid encoder pairing a SentenceTransformer dense model with FastEmbed BM25."""

    sparse_idf = True
    sparse_model_name = "Qdrant/bm25"

    def __init__(
        self,
        model_name: str,
        dim: int,
        batch_size: int = 32,
        document_prefix: str = "",
        query_prefix: str = "",
        padding_side: str | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")

        self.model_name = model_name
        self._dim = int(dim)
        self.batch_size = batch_size
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix
        self.padding_side = padding_side

        self._dense_model: SentenceTransformer | None = None
        self._sparse_model: SparseTextEmbedding | None = None
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        return self._dim

    def _get_dense_model(self) -> SentenceTransformer:
        if self._dense_model is None:
            device = get_device()
            dtype = get_preferred_dtype(device)
            model_kwargs = {"dtype": dtype} if device.type != "cpu" else {}
            tokenizer_kwargs = {"padding_side": self.padding_side} if self.padding_side else None
            self._dense_model = SentenceTransformer(
                self.model_name,
                device=str(device),
                model_kwargs=model_kwargs,
                tokenizer_kwargs=tokenizer_kwargs,
            )
        return self._dense_model

    def _get_sparse_model(self) -> SparseTextEmbedding:
        if self._sparse_model is None:
            self._sparse_model = SparseTextEmbedding(model_name=self.sparse_model_name)
        return self._sparse_model

    def _encode_batch(
        self,
        dense_texts: list[str],
        sparse_texts: list[str],
        batch_size: int,
    ) -> tuple[list[list[float]], list[models.SparseVector]]:
        if not dense_texts:
            return [], []

        with self._lock:
            dense_arr = self._get_dense_model().encode(
                dense_texts,
                normalize_embeddings=True,
                batch_size=batch_size,
                show_progress_bar=False,
            )
            sparse_items = list(self._get_sparse_model().embed(sparse_texts))
        return (
            _to_dense_vectors(dense_arr),
            [_to_sparse_vector(item) for item in sparse_items],
        )

    def encode_documents(
        self,
        texts: list[str],
    ) -> tuple[list[list[float]], list[models.SparseVector]]:
        if not texts:
            return [], []
        dense_texts = [f"{self.document_prefix}{t}" for t in texts] if self.document_prefix else texts
        return self._encode_batch(dense_texts, texts, batch_size=self.batch_size)

    def encode_query(
        self,
        query: str,
    ) -> tuple[list[float], models.SparseVector]:
        dense_text = f"{self.query_prefix}{query}" if self.query_prefix else query
        dense_vecs, sparse_vecs = self._encode_batch([dense_text], [query], batch_size=1)
        return dense_vecs[0], sparse_vecs[0]

    def unload(self) -> None:
        with self._lock:
            dense_model = self._dense_model
            sparse_model = self._sparse_model
            self._dense_model = None
            self._sparse_model = None
        del sparse_model
        cleanup_vram(dense_model)


class JinaCodeEncoder(SentenceTransformerBm25Encoder):
    """Hybrid encoder backed by jinaai/jina-code-embeddings-1.5b + BM25."""

    def __init__(
        self,
        model_name: str = "jinaai/jina-code-embeddings-1.5b",
        batch_size: int = 32,
        document_prefix: str = "Candidate xml snippet:\n",
        query_prefix: str = "",
    ) -> None:
        super().__init__(
            model_name=model_name,
            dim=1536,
            batch_size=batch_size,
            document_prefix=document_prefix,
            query_prefix=query_prefix,
        )


class Qwen3Encoder(SentenceTransformerBm25Encoder):
    """Hybrid encoder backed by Qwen/Qwen3-Embedding-8B + BM25."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-8B",
        batch_size: int = 16,
        document_prefix: str = "",
        query_prefix: str = "",
    ) -> None:
        super().__init__(
            model_name=model_name,
            dim=4096,
            batch_size=batch_size,
            document_prefix=document_prefix,
            query_prefix=query_prefix,
            padding_side="left",
        )
