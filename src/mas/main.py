import logging
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from mas import (
    CRITIC_SYSTEM_PROMPT,
    DIFF_SYSTEM_PROMPT,
    REACT_SYSTEM_PROMPT,
    TOOL_RETRIEVAL_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
    GeneratorCriticTopology,
    OrchestratorWorkerTopology,
    PEVBehavior,
    ReActBehavior,
    SingleAgentTopology,
    SinglePassBehavior,
    XmlDiffHarness,
)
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

    with pipeline:
        chunks_b = pipeline.chunk(file_b_xml, doc_id="file_b")
        indexed_count = pipeline.index_chunks(chunks_b, recreate=True)
        logging.info("Indexed %d chunks from File B into '%s'.", indexed_count, pipeline.collection_name)

        harness = XmlDiffHarness(
            pipeline=pipeline,
            llm=llm,
            diff_prompt=DIFF_SYSTEM_PROMPT,
            # Pass any Topology object with its prompt & parameters:
            #   SingleAgentTopology(scratchpad_path="scratchpad.json")
            #   GeneratorCriticTopology(max_rounds=2, critic_tool_calls=1, critic_prompt=CRITIC_SYSTEM_PROMPT, tool_retrieval_prompt=TOOL_RETRIEVAL_PROMPT)
            #   OrchestratorWorkerTopology(max_concurrency=2, verifier_prompt=VERIFIER_SYSTEM_PROMPT)
            topology=OrchestratorWorkerTopology(
                max_concurrency=2,
                verifier_prompt=VERIFIER_SYSTEM_PROMPT,
            ),
            # Pass any Behavior object with its prompt & parameters:
            #   SinglePassBehavior(top_n=3)
            #   PEVBehavior(max_retries=2, max_tool_calls=1, tool_retrieval_prompt=TOOL_RETRIEVAL_PROMPT)
            #   ReActBehavior(max_steps=4, tool_top_n=3, react_prompt=REACT_SYSTEM_PROMPT)
            behavior=PEVBehavior(
                max_retries=2,
                max_tool_calls=1,
                tool_retrieval_prompt=TOOL_RETRIEVAL_PROMPT,
            ),
            doc_id="file_b",
        )
        diff_json = harness.run(source_xml=file_a_xml, target_xml=file_b_xml)

        output_path = project_root / "diff_output.json"
        output_path.write_text(diff_json, encoding="utf-8")
        logging.info("Saved diff output to %s", output_path)
        print(diff_json)


if __name__ == "__main__":
    main()
