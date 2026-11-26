from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool
from qdrant_client import QdrantClient

from .chunking import AdaptiveChunker, BaseChunker
from .embedding import BaseHybridEncoder, BgeM3Encoder
from .indexing import index_documents
from .reranking import BaseReranker
from .retrieval import BaseRetriever, HierarchicalRetriever


def format_documents(docs: list[Document], separator: str = "\n\n---\n\n") -> str:
    return separator.join(doc.page_content for doc in docs)


@dataclass
class XMLRagPipeline:
    """Modular RAG pipeline combining chunking, hybrid encoding, retrieval, and optional reranking."""

    qdrant_client: QdrantClient
    collection_name: str
    chunker: BaseChunker = field(default_factory=AdaptiveChunker)
    encoder: BaseHybridEncoder = field(default_factory=BgeM3Encoder)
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

    def retrieve(
        self,
        query: Document | str,
        top_k: int = 5,
        doc_id: str | None = None,
    ) -> list[Document]:
        top_k = int(top_k)
        if top_k <= 0:
            return []

        query_doc = Document(page_content=query) if isinstance(query, str) else query
        retrieval_top_k = top_k * 2 if self.reranker else top_k

        candidates = self.retriever.retrieve(
            query_doc=query_doc,
            client=self.qdrant_client,
            collection_name=self.collection_name,
            encoder=self.encoder,
            top_k=retrieval_top_k,
            doc_id=doc_id,
        )

        if self.reranker and candidates:
            return self.reranker.rerank(query_doc, candidates, top_n=top_k)
        return candidates[:top_k]

    def create_search_tool(
        self,
        top_k: int = 5,
        doc_id: str | None = None,
        max_calls: int | None = 5,
        name: str = "search_target_xml",
    ) -> BaseTool:
        default_top_k = int(top_k)
        call_count = 0

        @tool(
            name,
            description="Retrieve relevant XML chunks from the indexed target XML (File B) based on a search query.",
        )
        def search_xml_tool(query: str, top_k: int = default_top_k) -> str:
            nonlocal call_count
            call_count += 1
            if max_calls is not None and call_count > max_calls:
                return "Maximum additional retrievals reached. Use the context already provided."

            docs = self.retrieve(query=query, top_k=int(top_k), doc_id=doc_id)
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

