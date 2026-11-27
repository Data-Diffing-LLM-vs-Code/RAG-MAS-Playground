import logging
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from rag.agent import XmlDiffAgent
from rag.chunking import AdaptiveChunker
from rag.embedding import BgeM3Encoder
from rag.indexing import get_qdrant_client
from rag.pipeline import XMLRagPipeline
from rag.reranking import BgeReranker
from rag.retrieval import HierarchicalRetriever


PROMPT_TEMPLATE = """
You are an expert XML mapping and data analysis assistant.
You are analyzing a specific chunk from Source XML (File A) against the retrieved context from Target XML (File B).

IMPORTANT RULES:
1. Return all line-by-line Modifications/Deletions/Additions required to transform XML File A into XML File B as valid JSON matching the provided schema.
2. Use the exact integer N from 'Line N:' in the Source Chunk for the Line field.
3. Never report unchanged lines or outer ancestor wrapper tags as Modified (if oldValue and newValue are identical, omit them completely).
4. Even IF lines have been added/removed, still reference the original line number from file A. I.e. if a line is removed, subsequent line numbers should NOT be decremented.
OUTPUT FORMAT:
[
    {
        "line": int
        "type": "Removed" | "Added" | "Modified"
        "oldValue": str
        "newValue": str
    }
]

EXAMPLE:
File A:
<Voice>
    <Details>
        <authentication>true</authentication>
        <pitch>10</pitch>
        <method>book_show</method>
    </Details>
</Voice>


File B:
<Voice>
    <Details>
        <pitch unit="Kilohertz">10</pitch>
        <method>book_show</method>
        <gender>male</gender>
    </Details>
</Voice>

DESIRED OUTPUT:
[
	{
	"Line": 3,
	"type": "Removed",
	"oldValue": "<authentication>true</authentication>",
	"newValue": "",
	},
	{
	"Line": 4,
	"type": "Modified",
	"oldValue": "<pitch>10</pitch>",
	"newValue": "<pitch unit="Kilohertz">10</pitch>",
	},
	{
	"Line": 5,
	"type": "Added",
	"oldValue": "",
	"newValue": "<gender>male</gender>",
	}
]
"""

RETRIEVAL_SYSTEM_PROMPT = """
You check whether the initial retrieved chunks from Target XML (File B) already contain
the matching parent element for the given Source XML (File A) chunk.

RULES:
1. If the matching parent element (e.g. <popular_shelves> or <book>) is already present
   in the retrieved context—even if its child tags changed (e.g. <shelf> changed to <genre>)—reply
   ONLY with the single word: SUFFICIENT
2. Only if the matching parent element is completely missing from the initial context, call
   `retrieve_more_chunks_from_file_b` ONCE with a concise query (parent tag name / XPath).
"""

def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    project_root = Path(__file__).resolve().parent.parent.parent
    file_a_xml = (project_root / "data" / "file_a.xml").read_text(encoding="utf-8")
    file_b_xml = (project_root / "data" / "file_b.xml").read_text(encoding="utf-8")

    qdrant_client = get_qdrant_client()

    # configure the RAG pipeline
    pipeline = XMLRagPipeline(
        qdrant_client=qdrant_client,
        collection_name="xml_diff", # it would make sense to create a different collection for each encoder
        chunker=AdaptiveChunker(max_chars=25000, chunk_overlap=1000),  # or StructuralChunker()
        encoder=BgeM3Encoder(),  # or JinaCodeEncoder() / Qwen3Encoder()
        retriever=HierarchicalRetriever(
            prefetch_limit=30,
            depth_tolerance=1,
            strict_parent=False,
            depth_boost=0.20,
            parent_boost=0.25,
            xpath_boost=0.15,
        ),  # or HybridRetriever(prefetch_limit=30)
        reranker=BgeReranker(),  # or QwenReranker() / JinaReranker() || alle drei nehmen parameter top_n (int)
    )

    with pipeline:
        # 3. Chunk and index Target XML (File B)
        chunks_b = pipeline.chunk(file_b_xml, doc_id="file_b") # it would make sense to set the doc_id to a unique id for each test file
        indexed_count = pipeline.index_chunks(chunks_b, recreate=True) # recreate=True deletes the collection and re-indexes all chunks if they already exist
        logging.info("Indexed %d chunks from File B into collection '%s'.", indexed_count, pipeline.collection_name)

        # ChatOllama can be used interchangeably with any other langchain llm api class
        llm = ChatOllama(
            model="hf.co/bartowski/google_gemma-4-26B-A4B-it-GGUF:Q4_K_M",
            temperature=0.15,
            top_p=0.95,
            top_k=64,
            reasoning=False,
            num_ctx=50000,
            num_predict=20000,
            repeat_penalty=1.15,
            repeat_last_n=256,
        )

        diff_agent = XmlDiffAgent(
            pipeline=pipeline,
            llm=llm,
            doc_id="file_b",
            system_prompt=PROMPT_TEMPLATE,
            retrieval_system_prompt=RETRIEVAL_SYSTEM_PROMPT,
        )
        diff_json = diff_agent.run(
            question="Instruction: Find all differences required to transform File A into File B.",
            source_xml=file_a_xml,
        )

        output_path = project_root / "diff_output.json"
        output_path.write_text(diff_json, encoding="utf-8")
        logging.info("Saved diff output to %s", output_path)
        print(diff_json)


if __name__ == "__main__":
    main()
