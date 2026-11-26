# Modular XML Diff RAG Library

A lightweight, modular LangChain + Qdrant RAG library for diffing two XML files, designed to be embedded into an existing FastAPI project.

## Supported Embedding Models & Qdrant Dimensions

The Qdrant collection's dense vector dimension and sparse vector configuration are automatically set based on the selected encoder:

| Encoder Class | Dense Dimension | Sparse Vector Config |
| --- | --- | --- |
| `BgeM3Encoder` | `1024` | Learned lexical weights |
| `JinaCodeEncoder` | `1536` | BM25 (`Modifier.IDF`) |
| `Qwen3Encoder` | `4096` | BM25 (`Modifier.IDF`) |

## Usage Example

### 1. Configure the Pipeline

Each stage (`BaseChunker`, `BaseHybridEncoder`, `BaseRetriever`, `BaseReranker`) can be swapped independently:

```python
from rag import (
    AdaptiveChunker,
    BgeM3Encoder,
    BgeReranker,
    HierarchicalRetriever,
    XMLRagPipeline,
    get_qdrant_client,
)

qdrant_client = get_qdrant_client(location="http://localhost:6333")

pipeline = XMLRagPipeline(
    qdrant_client=qdrant_client,
    collection_name="xml_diff",
    chunker=AdaptiveChunker(max_chars=2000),  # or StructuralChunker()
    encoder=BgeM3Encoder(),  # or JinaCodeEncoder() / Qwen3Encoder()
    retriever=HierarchicalRetriever(),  # or HybridRetriever()
    reranker=BgeReranker(),  # or QwenReranker() / JinaReranker() / None
)
```

### 2. Chunk & Index Target XML (File B)

Chunk and index Target XML (File B) once, separately from running diffs:

```python
chunks_b = pipeline.chunk(file_b_xml, doc_id="file_b")
pipeline.index_chunks(chunks_b, skip_if_exists=True)
```

Or run the end-to-end showcase in `src/rag/main.py`:

```bash
uv run python -m rag.main
```

### 3. Pre-Inference RAG, Agentic Search Tool, or Full Diff Agent

Before calling your LLM / agent, retrieve initial context for a File A chunk (or query), and optionally attach the LangChain search tool for agentic follow-up lookups:

```python
from langchain.agents import create_agent

# Pre-inference RAG
chunks_a = pipeline.chunk(file_a_xml, doc_id="file_a")
initial_docs = pipeline.retrieve(chunks_a[0], top_k=3, doc_id="file_b")
initial_context = pipeline.format_context(initial_docs)

# Agentic search tool for LangChain / LangGraph agents
search_tool = pipeline.create_search_tool(top_k=5, doc_id="file_b", max_calls=1)
agent = create_agent(model=your_llm, tools=[search_tool])
```

Or run the built-in `XmlDiffAgent`:

```python
from rag import DEFAULT_OLLAMA_MODEL, XmlDiffAgent

diff_agent = XmlDiffAgent(
    pipeline=pipeline,
    model_name=DEFAULT_OLLAMA_MODEL,
    doc_id="file_b",
)
diff_json = diff_agent.run(
    question="Find all differences required to transform File A into File B.",
    source_xml=file_a_xml,
)
```
