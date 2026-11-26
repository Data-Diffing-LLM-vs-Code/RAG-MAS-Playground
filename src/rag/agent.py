from dataclasses import dataclass
from enum import Enum
import json
import logging
import re
import time
from typing import Any

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy, ProviderStrategy
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from ollama import ResponseError
from pydantic import BaseModel, Field

from .pipeline import XMLRagPipeline

logger = logging.getLogger(__name__)


class ChangeType(str, Enum):
    ADDED = "Added"
    REMOVED = "Removed"
    MODIFIED = "Modified"


class XmlDiffItem(BaseModel):
    Line: int = Field(description="Exact 1-based line number from File A")
    type: ChangeType = Field(description="Type of change: Added, Removed, or Modified")
    oldValue: str = Field(default="", description="Original XML line(s) in File A (empty if Added)")
    newValue: str = Field(default="", description="Updated XML line(s) in File B (empty if Removed)")


class XmlDiffOutput(BaseModel):
    changes: list[XmlDiffItem] = Field(
        default_factory=list,
        description="Ordered list of XML differences needed to transform File A into File B",
    )


def line_sort_key(item: dict) -> float:
    raw_line = item.get("Line")
    try:
        return int(raw_line)
    except (TypeError, ValueError):
        return float("inf")


def filter_and_dedupe_diffs(diffs: list[dict]) -> list[dict]:
    seen: set[tuple[int | str | None, str, str, str]] = set()
    cleaned: list[dict] = []

    for item in diffs:
        change_type = str(item.get("type", "")).strip()
        old_val = str(item.get("oldValue", ""))
        new_val = str(item.get("newValue", ""))

        if change_type.lower() == "modified" and old_val.strip() == new_val.strip():
            continue
        if change_type.lower() == "added" and not new_val.strip():
            continue
        if change_type.lower() == "removed" and not old_val.strip():
            continue

        key = (item.get("Line"), change_type.lower(), old_val.strip(), new_val.strip())
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(item)

    return cleaned


def adjust_line_offsets(sorted_diffs: list[dict]) -> list[dict]:
    line_offset = 0
    pending_offset = 0
    prev_orig_line: int | None = None
    adjusted_diffs = []

    for item in sorted_diffs:
        raw_line = item.get("Line")
        try:
            orig_line = int(raw_line)
        except (TypeError, ValueError):
            adjusted_diffs.append(item)
            continue

        if prev_orig_line is not None and orig_line != prev_orig_line:
            line_offset += pending_offset
            pending_offset = 0

        updated_item = dict(item)
        updated_item["Line"] = max(1, orig_line + line_offset)
        adjusted_diffs.append(updated_item)
        prev_orig_line = orig_line

        change_type = str(item.get("type", "")).strip().lower()
        old_val = str(item.get("oldValue", ""))
        new_val = str(item.get("newValue", ""))

        old_line_count = len(old_val.splitlines()) if old_val else 0
        new_line_count = len(new_val.splitlines()) if new_val else 0

        if change_type == "removed":
            pending_offset -= max(1, old_line_count)
        elif change_type == "added":
            pending_offset += max(1, new_line_count)
        else:
            pending_offset += new_line_count - old_line_count

    return adjusted_diffs


_EMPTY_PAIR_RE = re.compile(r"<([A-Za-z_][\w:.-]*)([^>]*)>\s*</\1>")
_SELF_CLOSE_SPACE_RE = re.compile(r"\s+/>")


def _normalize_xml_line(line: str) -> str:
    collapsed = " ".join(line.strip().split())
    collapsed = _EMPTY_PAIR_RE.sub(r"<\1\2/>", collapsed)
    return _SELF_CLOSE_SPACE_RE.sub("/>", collapsed)


def attach_line_numbers(chunk, full_xml_lines: list[str]) -> str:
    meta = chunk.metadata or {}
    start_line = int(meta.get("start_line") or 1)
    depth = int(meta.get("depth") or 0)
    prefix_count = depth + (1 if meta.get("sub_chunk") is not None else 0)

    chunk_lines = chunk.page_content.splitlines()
    if prefix_count * 2 >= len(chunk_lines):
        prefix_count = 0

    normalized_full_lines = [_normalize_xml_line(line) for line in full_xml_lines]
    body_start_idx = max(0, start_line - 1)

    def _matches(idx: int, stripped: str, norm_line: str) -> bool:
        return full_xml_lines[idx].strip() == stripped or normalized_full_lines[idx] == norm_line

    # Resolve leading synthetic ancestor open tags inner-to-outer up to body_start_idx
    ancestor_line_nos: list[int | None] = [None] * prefix_count
    anc_cursor = body_start_idx
    for i in range(prefix_count - 1, -1, -1):
        stripped = chunk_lines[i].strip()
        norm_line = _normalize_xml_line(chunk_lines[i])
        for idx in range(anc_cursor, -1, -1):
            if _matches(idx, stripped, norm_line):
                ancestor_line_nos[i] = idx + 1
                anc_cursor = idx - 1
                break

    numbered_lines: list[str] = []
    for i in range(prefix_count):
        line_no = ancestor_line_nos[i]
        numbered_lines.append(f"Line {line_no}: {chunk_lines[i]}" if line_no is not None else f"Line ?: {chunk_lines[i]}")

    body_cursor = body_start_idx
    if prefix_count > 0 and ancestor_line_nos[-1] == body_start_idx + 1:
        body_cursor += 1
    for line in chunk_lines[prefix_count:]:
        stripped = line.strip()
        norm_line = _normalize_xml_line(line)
        matched_line_no = None

        for idx in range(body_cursor, len(full_xml_lines)):
            if _matches(idx, stripped, norm_line):
                matched_line_no = idx + 1
                body_cursor = idx + 1
                break

        if matched_line_no is not None:
            numbered_lines.append(f"Line {matched_line_no}: {line}")
        else:
            numbered_lines.append(f"Line ?: {line}")

    return "\n".join(numbered_lines)


@dataclass
class XmlDiffAgent:
    """Agentic XML diff runner backed by an XMLRagPipeline."""

    pipeline: XMLRagPipeline
    system_prompt: str
    reasoning: bool = False
    doc_id: str | None = None
    initial_top_k: int = 3
    tool_top_k: int = 5
    llm: Any = None
    max_tool_calls: int = 1
    recursion_limit: int = 6

    def diff_chunk(
        self,
        user_prompt: str,
        chunk: Document,
        full_xml_lines: list[str],
    ) -> list[dict]:
        initial_docs = self.pipeline.retrieve(
            query=chunk,
            top_k=self.initial_top_k,
            doc_id=self.doc_id,
        )
        initial_retrieval = self.pipeline.format_context(initial_docs)
        numbered_source_chunk = attach_line_numbers(chunk, full_xml_lines)

        search_tool = self.pipeline.create_search_tool(
            top_k=self.tool_top_k,
            doc_id=self.doc_id,
            max_calls=self.max_tool_calls,
            name="retrieve_more_chunks_from_file_b",
        )
        agent = create_agent(
            model=self.llm,
            tools=[search_tool],
            system_prompt=self.system_prompt,
            #response_format=ToolStrategy(XmlDiffOutput, handle_errors=True),
            response_format=ProviderStrategy(XmlDiffOutput),
        )
        input = {
            "messages": [{
                "role": "user",
                "content": (
                    f"{user_prompt}\n"
                    f"---- SOURCE CHUNK FILE A ----\n{numbered_source_chunk}\n\n"
                    f"---- INITIAL RETRIEVED CONTEXT FROM FILE B ----\n{initial_retrieval}"
                ),
            }]
        }

        response = agent.invoke(
            input=input,
            config={"recursion_limit": self.recursion_limit},
        )
        structured = response.get("structured_response")
        if not structured:
            return []
        return [item.model_dump(mode="json") for item in structured.changes]

    def run(
        self,
        question: str,
        source_xml: str,
        source_chunks: list[Document] | None = None,
    ) -> str:
        chunks = source_chunks if source_chunks is not None else self.pipeline.chunk(source_xml, doc_id="file_a")
        merged_diffs: list[dict] = []
        full_xml_lines = source_xml.splitlines()

        for i, chunk in enumerate(chunks):
            t0 = time.perf_counter()
            xpath = chunk.metadata.get("xpath", "")
            logger.info("Processing File A Chunk %d/%d (%s)...", i + 1, len(chunks), xpath)

            chunk_diffs = self.diff_chunk(question, chunk, full_xml_lines)
            merged_diffs.extend(chunk_diffs)

            elapsed = time.perf_counter() - t0
            logger.info("Done in %.1fs (%d changes detected)", elapsed, len(chunk_diffs))

        cleaned_diffs = filter_and_dedupe_diffs(merged_diffs)
        cleaned_diffs.sort(key=line_sort_key)
        final_diffs = adjust_line_offsets(cleaned_diffs)
        return json.dumps(final_diffs, indent=2, ensure_ascii=False)
