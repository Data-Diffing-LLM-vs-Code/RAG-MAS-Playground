import logging
from pathlib import Path

from dotenv import load_dotenv

from rag import (
    AdaptiveChunker,
    BgeM3Encoder,
    BgeReranker,
    HierarchicalRetriever,
    XMLRagPipeline,
    get_qdrant_client,
)


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    project_root = Path(__file__).resolve().parent.parent.parent
    file_a_xml = (project_root / "data" / "file_a.xml").read_text(encoding="utf-8")
    file_b_xml = (project_root / "data" / "file_b.xml").read_text(encoding="utf-8")

    pipeline = XMLRagPipeline(
        qdrant_client=get_qdrant_client(),
        collection_name="xml_diff",
        chunker=AdaptiveChunker(max_chars=25000, chunk_overlap=1000),  # or StructuralChunker()
        encoder=BgeM3Encoder(),  # or JinaCodeEncoder() / Qwen3Encoder()
        retriever=HierarchicalRetriever(),  # or VectorRetriever()
        reranker=BgeReranker(),  # or JinaReranker() / QwenReranker()
    )

    with pipeline:
        chunks_b = pipeline.chunk(file_b_xml, doc_id="file_b")
        indexed = pipeline.index_chunks(chunks_b, recreate=True)
        logging.info("Indexed %d chunks from File B.", indexed)

        # Direct two-stage RAG search (Stage 1: K=25 -> Stage 2: Top-3)
        chunks_a = pipeline.chunk(file_a_xml, doc_id="file_a")
        top_docs = pipeline.search(chunks_a[0], doc_id="file_b")
        logging.info("Retrieved %d reranked chunks for first File A chunk.", len(top_docs))

        # LangChain tool for agentic search
        search_tool = pipeline.create_search_tool(doc_id="file_b")
        logging.info("Created LangChain tool: %s", search_tool.name)


if __name__ == "__main__":
    main()
