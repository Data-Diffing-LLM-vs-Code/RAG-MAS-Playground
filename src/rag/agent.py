import json
import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from ollama import ResponseError
from pydantic import BaseModel, Field, ValidationError

from .pipeline import XMLRagPipeline

logger = logging.getLogger(__name__)


class ChangeType(str, Enum):
    ADDED = "Added"
    REMOVED = "Removed"
    MODIFIED = "Modified"


class XmlDiffItem(BaseModel):
    line: int = Field(description="Exact 1-based line number from File A")
    type: ChangeType = Field(description="Type of change: Added, Removed, or Modified")
    oldValue: str = Field(description="Original XML line(s) in File A (empty if Added)")
    newValue: str = Field(description="Updated XML line(s) in File B (empty if Removed)")


class XmlDiffOutput(BaseModel):
    changes: list[XmlDiffItem] = Field(
        default_factory=list,
        description="Ordered list of XML differences needed to transform File A into File B",
    )


@dataclass
class XmlDiffAgent:
    """Finds XML differences between File A and an indexed File B"""

    pipeline: XMLRagPipeline
    system_prompt: str
    retrieval_system_prompt: str
    llm: Any
    doc_id: str | None = None
    initial_top_k: int = 3
    tool_top_k: int = 5
    max_tool_calls: int = 1

    def run(
            self,
            question: str,
            source_xml: str,
            source_chunks: list[Document] | None = None,
    ) -> str:
        """
        Chunk File A, diff every chunk against File B in 2 steps.

        Step 1: Optionally call a search tool if the initial File B chunks are missing context.
        Step 2: Ask the LLM for structured JSON diffs

        The reason it's split up in two steps is because the AI would get confused and output in a bogus JSON schema
        instead of either the tool calling schema OR the output schema :(
        """
        chunks = source_chunks if source_chunks is not None else self.pipeline.chunk(source_xml, doc_id="file_a")
        file_a_lines = source_xml.splitlines()
        all_diffs: list[dict] = []

        for i, chunk in enumerate(chunks, start=1):
            start_time = time.perf_counter()
            xpath = chunk.metadata.get("xpath", "")
            logger.info("Processing File A Chunk %d/%d (%s)...", i, len(chunks), xpath)

            chunk_diffs = self.diff_chunk(question, chunk, file_a_lines)
            all_diffs.extend(chunk_diffs)

            elapsed = time.perf_counter() - start_time
            logger.info("Done in %.1fs (%d changes detected)", elapsed, len(chunk_diffs))

        # Clean up duplicates
        cleaned = clean_diffs(all_diffs)
        cleaned.sort(key=lambda item: item["Line"])
        return json.dumps(cleaned, indent=2, ensure_ascii=False)

    def diff_chunk(
            self,
            user_prompt: str,
            chunk: Document,
            file_a_lines: list[str],
    ) -> list[dict]:
        # Retrieve initial matching chunks from File B
        initial_docs = self.pipeline.retrieve(query=chunk, top_k=self.initial_top_k, doc_id=self.doc_id)
        initial_context = self.pipeline.format_context(initial_docs)

        # Prefix each line of the File A chunk with "Line N:" so the LLM knows exact line numbers
        numbered_chunk = attach_line_numbers(chunk, file_a_lines)

        # Step 1: Let the LLM optionally retrieve more chunks from File B
        extra_context = self._get_extra_context(numbered_chunk, initial_context)

        # Combine all File B context for Step 2
        file_b_context = f"---- INITIAL RETRIEVED CONTEXT FROM FILE B ----\n{initial_context}"
        if extra_context:
            file_b_context += f"\n\n---- ADDITIONAL RETRIEVED CONTEXT FROM FILE B ----\n{extra_context}"

        # Step 2: Generate the structured JSON diff
        return self._generate_diff(user_prompt, numbered_chunk, file_b_context)

    def _get_extra_context(self, numbered_chunk: str, initial_context: str) -> str:
        """Step 1"""
        if self.max_tool_calls <= 0:
            return ""

        search_tool = self.pipeline.create_search_tool(
            top_k=self.tool_top_k,
            doc_id=self.doc_id,
            max_calls=self.max_tool_calls,
            name="retrieve_more_chunks_from_file_b",
        )
        messages = [
            {"role": "system", "content": self.retrieval_system_prompt},
            {
                "role": "user",
                "content": (
                    f"---- SOURCE CHUNK FILE A ----\n{numbered_chunk}\n\n"
                    f"---- INITIAL RETRIEVED CONTEXT FROM FILE B ----\n{initial_context}"
                ),
            },
        ]

        try:
            ai_msg = self.llm.bind_tools([search_tool]).invoke(messages)
        except ResponseError as exc:
            logger.warning("Retrieval tool step failed (%s); continuing with initial context.", exc)
            return ""

        # Execute any tool calls the LLM requested (up to max_tool_calls)
        results: list[str] = []
        for tool_call in ai_msg.tool_calls[:self.max_tool_calls]:
            if tool_call.get("name") == search_tool.name:
                output = search_tool.invoke(tool_call.get("args", {}))
                if output:
                    results.append(str(output))

        return "\n\n---\n\n".join(results)

    def _generate_diff(self, user_prompt: str, numbered_chunk: str, file_b_context: str) -> list[dict]:
        """Step 2"""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": (
                    f"{user_prompt}\n"
                    f"---- SOURCE CHUNK FILE A ----\n{numbered_chunk}\n\n"
                    f"{file_b_context}"
                ),
            },
        ]

        structured_llm = self.llm.with_structured_output(XmlDiffOutput, method="json_schema")
        try:
            result: XmlDiffOutput | None = structured_llm.invoke(messages)
            if not result:
                return []
            return [item.model_dump(mode="json") for item in result.changes]
        except (OutputParserException, ValidationError, ValueError, ResponseError) as exc:
            logger.warning("Structured diff failed (%s).", exc)
            return []


# -------------------------
# helper functions for attaching line numbers


def attach_line_numbers(chunk: Document, file_a_lines: list[str]) -> str:
    """Prefix every line in `chunk` with its 1-based line number from File A (e.g. 'Line 42: <id>1</id>')."""
    meta = chunk.metadata
    start_idx = int(meta["start_line"])
    chunk_lines = chunk.page_content.splitlines()

    # Chunks start with wrapper opening tags for their parent/ancestor elements.
    wrapper_count = int(meta["depth"]) + (1 if meta.get("sub_chunk") is not None else 0)
    if wrapper_count * 2 >= len(chunk_lines):
        wrapper_count = 0

    def matches(file_idx: int, chunk_line: str) -> bool:
        return (
                file_a_lines[file_idx].strip() == chunk_line.strip()
        )

    # 1. Find line numbers for the leading wrapper tags by searching backwards from start_idx
    wrapper_lines: list[int | None] = [None] * wrapper_count
    cursor = start_idx
    for i in range(wrapper_count - 1, -1, -1):
        for file_idx in range(cursor, -1, -1):
            if matches(file_idx, chunk_lines[i]):
                wrapper_lines[i] = file_idx + 1
                cursor = file_idx - 1
                break

    numbered = [
        f"Line {line_no if line_no is not None else '?'}: {chunk_lines[i]}"
        for i, line_no in enumerate(wrapper_lines)
    ]

    # 2. Find line numbers for the chunk body by searching forwards from start_idx
    body_cursor = start_idx
    if wrapper_count > 0 and wrapper_lines[-1] == start_idx + 1:
        body_cursor += 1

    for line in chunk_lines[wrapper_count:]:
        found_line = None
        for file_idx in range(body_cursor, len(file_a_lines)):
            if matches(file_idx, line):
                found_line = file_idx + 1
                body_cursor = file_idx + 1
                break
        numbered.append(f"Line {found_line if found_line is not None else '?'}: {line}")

    return "\n".join(numbered)


def clean_diffs(diffs: list[dict]) -> list[dict]:
    """Remove broken diffs and duplicates."""
    seen: set[tuple[int, str, str, str]] = set()
    cleaned: list[dict] = []

    for item in diffs:
        change_type = str(item.get("type", "")).strip().lower()
        old_val = str(item.get("oldValue", "")).strip()
        new_val = str(item.get("newValue", "")).strip()

        # Skip broken diffs
        if change_type == "modified" and old_val == new_val:
            continue
        if change_type == "added" and not new_val:
            continue
        if change_type == "removed" and not old_val:
            continue

        # Deduplicate across overlapping chunks
        key = (int(item["Line"]), change_type, old_val, new_val)
        if key not in seen:
            seen.add(key)
            cleaned.append(item)

    return cleaned
