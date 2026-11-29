from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool
from qdrant_client import QdrantClient

from .chunking import AdaptiveChunker, BaseChunker
from .config import RERANK_TOP_N, RETRIEVAL_TOP_K
from .embedding import BaseEncoder, BgeM3Encoder
from .indexing import index_documents
from .reranking import BaseReranker
from .retrieval import BaseRetriever, HierarchicalRetriever


def format_documents(docs: list[Document], separator: str = "\n\n---\n\n") -> str:
    return separator.join(doc.page_content for doc in docs)


@dataclass
class XMLRagPipeline:
    """Two-stage RAG pipeline: XML chunking -> Qdrant indexing -> coarse retrieval (K=25) -> reranking (Top-3)."""

    qdrant_client: QdrantClient
    collection_name: str
    chunker: BaseChunker = field(default_factory=AdaptiveChunker)
    encoder: BaseEncoder = field(default_factory=BgeM3Encoder)
    retriever: BaseRetriever = field(default_factory=HierarchicalRetriever)
    reranker: BaseReranker | None = None

    def chunk(self, xml_string: str, doc_id: str | None = None) -> list[Document]:
        return self.chunker.chunk(xml_string, doc_id=doc_id)

    def index_chunks(
        self,
        chunks: list[Document],
        recreate: bool = False,
        skip_if_exists: bool = False,
    ) -> int:
        return index_documents(
            documents=chunks,
            client=self.qdrant_client,
            collection_name=self.collection_name,
            encoder=self.encoder,
            recreate=recreate,
            skip_if_exists=skip_if_exists,
        )

    def search(
        self,
        query: Document | str,
        top_n: int = RERANK_TOP_N,
        candidate_k: int = RETRIEVAL_TOP_K,
        doc_id: str | None = None,
    ) -> list[Document]:
        """Run two-stage retrieval: fetch candidate_k chunks from Qdrant, then rerank to top_n."""
        top_n = int(top_n)
        if top_n <= 0:
            return []

        query_doc = Document(page_content=query) if isinstance(query, str) else query
        stage1_k = max(int(candidate_k), top_n) if self.reranker else top_n

        # Stage 1: Coarse retrieval (Grobselektion)
        candidates = self.retriever.retrieve(
            query_doc=query_doc,
            client=self.qdrant_client,
            collection_name=self.collection_name,
            encoder=self.encoder,
            top_k=stage1_k,
            doc_id=doc_id,
        )

        # Stage 2: Fine reranking (Feinselektion)
        if self.reranker and candidates:
            return self.reranker.rerank(query_doc, candidates, top_n=top_n)
        return candidates[:top_n]

    def retrieve(
        self,
        query: Document | str,
        top_k: int = RERANK_TOP_N,
        candidate_k: int = RETRIEVAL_TOP_K,
        doc_id: str | None = None,
    ) -> list[Document]:
        """Alias for search()."""
        return self.search(query=query, top_n=top_k, candidate_k=candidate_k, doc_id=doc_id)

    def create_search_tool(
        self,
        top_n: int = RERANK_TOP_N,
        candidate_k: int = RETRIEVAL_TOP_K,
        doc_id: str | None = None,
        max_calls: int | None = 5,
        name: str = "search_target_xml",
    ) -> BaseTool:
        """Create a LangChain tool for agentic RAG search over the indexed XML chunks."""
        default_top_n = int(top_n)
        call_count = 0

        @tool(
            name,
            description=(
                "Retrieve the most relevant XML chunks from the indexed target XML (File B). "
                "Optionally pass parent, xpath, or depth metadata to narrow the search to a subtree."
            ),
        )
        def search_xml_tool(
            query: str,
            top_k: int = default_top_n,
            parent: str | None = None,
            xpath: str | None = None,
            depth: int | None = None,
        ) -> str:
            nonlocal call_count
            call_count += 1
            if max_calls is not None and call_count > max_calls:
                return "Maximum additional retrievals reached. Use the context already provided."

            metadata = {}
            if parent:
                metadata["parent"] = parent
            if xpath:
                metadata["xpath"] = xpath
            if depth is not None:
                metadata["depth"] = depth

            query_doc = Document(page_content=query, metadata=metadata)
            docs = self.search(
                query=query_doc,
                top_n=int(top_k),
                candidate_k=candidate_k,
                doc_id=doc_id,
            )
            return format_documents(docs) if docs else "No matching XML chunks found."

        return search_xml_tool

    @staticmethod
    def format_context(docs: list[Document], separator: str = "\n\n---\n\n") -> str:
        return format_documents(docs, separator=separator)

    def unload(self) -> None:
        self.encoder.unload()
        if self.reranker is not None:
            self.reranker.unload()

    def __enter__(self) -> "XMLRagPipeline":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.unload()
