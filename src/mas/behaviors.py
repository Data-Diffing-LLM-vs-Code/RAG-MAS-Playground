from dataclasses import dataclass
import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage

from rag import RERANK_TOP_N, RETRIEVAL_TOP_K, XMLRagPipeline

from .models import GuardrailValidationError, XmlDiffOutput, validate_diff_json, verify_diff_against_files
from .prompts import DIFF_SYSTEM_PROMPT, REACT_SYSTEM_PROMPT, TOOL_RETRIEVAL_PROMPT

logger = logging.getLogger(__name__)


def invoke_diff_llm(llm: Any, messages: list[Any]) -> Any:
    """Invoke LLM for structured diff JSON (wraps any parsing/provider error as GuardrailValidationError)."""
    try:
        return llm.with_structured_output(XmlDiffOutput, method="json_schema").invoke(messages)
    except NotImplementedError:
        try:
            resp = llm.invoke(messages)
            return resp.content if hasattr(resp, "content") else resp
        except Exception as exc:
            raise GuardrailValidationError(f"LLM invocation failed: {exc}") from exc
    except Exception as exc:
        raise GuardrailValidationError(f"Structured output parsing failed: {exc}") from exc


def run_optional_tool_step(
    llm: Any,
    pipeline: XMLRagPipeline,
    numbered_chunk: str,
    context: str,
    doc_id: str | None,
    max_calls: int,
    top_n: int,
    prompt: str = TOOL_RETRIEVAL_PROMPT,
) -> str:
    """Run an optional RAG tool call in a separate turn so local LLMs don't mix tool & JSON schemas."""
    if max_calls <= 0:
        return ""
    search_tool = pipeline.create_search_tool(top_n=top_n, doc_id=doc_id, max_calls=max_calls, name="search_target_xml")
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content=f"---- FILE A ----\n{numbered_chunk}\n\n---- FILE B CONTEXT ----\n{context}"),
    ]
    try:
        ai_msg = llm.bind_tools([search_tool]).invoke(messages)
    except Exception as exc:
        logger.warning("Optional RAG tool call failed (%s); continuing with initial context.", exc)
        return ""

    extra = [
        str(search_tool.invoke(call.get("args", {})))
        for call in getattr(ai_msg, "tool_calls", [])[:max_calls]
        if call.get("name") == search_tool.name
    ]
    return "\n\n---\n\n".join(filter(None, extra))


def _diff_messages(
    numbered_chunk: str,
    context: str,
    extra: str = "",
    system_prompt: str = DIFF_SYSTEM_PROMPT,
) -> list[BaseMessage]:
    extra_block = f"\n\n---- INSTRUCTIONS & FEEDBACK ----\n{extra}" if extra else ""
    return [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=f"---- SOURCE CHUNK FILE A ----\n{numbered_chunk}\n\n---- CONTEXT FILE B ----\n{context}{extra_block}"
        ),
    ]


@dataclass
class SinglePassBehavior:
    """Control group: 1 RAG search + 1 LLM call, no verification or retries."""

    top_n: int = RERANK_TOP_N
    candidate_k: int = RETRIEVAL_TOP_K

    def diff_chunk(
        self,
        pipeline: XMLRagPipeline,
        llm: Any,
        chunk: Document,
        numbered_chunk: str,
        file_a_lines: list[str],
        doc_id: str | None = None,
        target_xml: str | None = None,
        extra_instructions: str = "",
        diff_prompt: str = DIFF_SYSTEM_PROMPT,
    ) -> list[dict]:
        docs = pipeline.search(chunk, top_n=self.top_n, candidate_k=self.candidate_k, doc_id=doc_id)
        context = pipeline.format_context(docs)
        try:
            msgs = _diff_messages(numbered_chunk, context, extra_instructions, system_prompt=diff_prompt)
            return validate_diff_json(invoke_diff_llm(llm, msgs))
        except GuardrailValidationError as exc:
            logger.warning("SinglePass dropping unparsable chunk output: %s", exc)
            return []


@dataclass
class PEVBehavior:
    """Plan -> Execute -> Verify -> Re-Plan loop (matching fig:pev-loop)."""

    initial_top_n: int = RERANK_TOP_N
    candidate_k: int = RETRIEVAL_TOP_K
    max_tool_calls: int = 1
    max_retries: int = 2
    strict_guardrails: bool = False
    tool_retrieval_prompt: str = TOOL_RETRIEVAL_PROMPT

    def diff_chunk(
        self,
        pipeline: XMLRagPipeline,
        llm: Any,
        chunk: Document,
        numbered_chunk: str,
        file_a_lines: list[str],
        doc_id: str | None = None,
        target_xml: str | None = None,
        extra_instructions: str = "",
        diff_prompt: str = DIFF_SYSTEM_PROMPT,
    ) -> list[dict]:
        # 1. Plan: initial RAG retrieval
        top_n, cand_k = self.initial_top_n, self.candidate_k
        context = pipeline.format_context(pipeline.search(chunk, top_n=top_n, candidate_k=cand_k, doc_id=doc_id))
        feedback = ""
        valid_diffs: list[dict] = []
        line_errors: list[str] = []
        ctx_errors: list[str] = []
        last_error: GuardrailValidationError | None = None

        for attempt in range(self.max_retries + 1):
            # 2. Execute: optional RAG tool call + JSON diff generation
            extra_rag = run_optional_tool_step(
                llm, pipeline, numbered_chunk, context, doc_id, self.max_tool_calls, top_n, prompt=self.tool_retrieval_prompt
            )
            full_context = f"{context}\n\n---- ADDITIONAL RAG CONTEXT ----\n{extra_rag}" if extra_rag else context
            notes = "\n\n".join(p for p in [extra_instructions, feedback] if p)

            # 3. Verify: JSON guardrail + File A/B checks
            try:
                msgs = _diff_messages(numbered_chunk, full_context, notes, system_prompt=diff_prompt)
                diffs = validate_diff_json(invoke_diff_llm(llm, msgs))
                last_error = None
            except GuardrailValidationError as exc:
                last_error = exc
                valid_diffs, line_errors, ctx_errors = [], [str(exc)], []
            else:
                file_b_ref = target_xml if target_xml is not None else full_context
                valid_diffs, line_errors, ctx_errors = verify_diff_against_files(diffs, file_a_lines, file_b_ref)
                if not line_errors and not ctx_errors:
                    return valid_diffs

            if attempt == self.max_retries:
                break

            # 4. Re-Plan: widen RAG search on missing context, pass repair notes on line/JSON errors
            plan_notes: list[str] = []
            if ctx_errors:
                top_n, cand_k = min(top_n + 3, 10), max(cand_k + 15, 40)
                context = pipeline.format_context(
                    pipeline.search(chunk.page_content, top_n=top_n, candidate_k=cand_k, doc_id=doc_id)
                )
                plan_notes.append("RAG search was widened; re-check File B matches:\n- " + "\n- ".join(ctx_errors))
            if line_errors:
                plan_notes.append("Fix JSON / File A line errors:\n- " + "\n- ".join(line_errors))
            feedback = "\n\n".join(plan_notes)

        if self.strict_guardrails and last_error is not None:
            raise last_error
        if self.strict_guardrails and not valid_diffs and (line_errors or ctx_errors):
            raise GuardrailValidationError("; ".join(line_errors + ctx_errors))
        logger.warning("PEV retries exhausted; keeping %d valid diff(s).", len(valid_diffs))
        return valid_diffs


@dataclass
class ReActBehavior:
    """Autonomous Reason <-> Action loop without fixed Plan/Re-Plan (matching fig:react-loop)."""

    tool_top_n: int = RERANK_TOP_N
    candidate_k: int = RETRIEVAL_TOP_K
    max_steps: int = 4
    strict_guardrails: bool = False
    react_prompt: str = REACT_SYSTEM_PROMPT

    def diff_chunk(
        self,
        pipeline: XMLRagPipeline,
        llm: Any,
        chunk: Document,
        numbered_chunk: str,
        file_a_lines: list[str],
        doc_id: str | None = None,
        target_xml: str | None = None,
        extra_instructions: str = "",
        diff_prompt: str = DIFF_SYSTEM_PROMPT,
    ) -> list[dict]:
        search_tool = pipeline.create_search_tool(
            top_n=self.tool_top_n, candidate_k=self.candidate_k, doc_id=doc_id, max_calls=self.max_steps
        )
        extra_block = f"\n\nADDITIONAL INSTRUCTIONS:\n{extra_instructions}" if extra_instructions else ""
        messages: list[BaseMessage] = [
            SystemMessage(content=self.react_prompt),
            HumanMessage(content=f"---- SOURCE CHUNK FILE A ----\n{numbered_chunk}{extra_block}"),
        ]
        seen_chunks: list[str] = []
        last_thought = ""

        for _ in range(self.max_steps):
            try:
                ai_msg = llm.bind_tools([search_tool]).invoke(messages)
            except Exception as exc:
                logger.warning("ReAct reasoning step failed (%s); finalizing.", exc)
                break
            messages.append(ai_msg)
            tool_calls = getattr(ai_msg, "tool_calls", None)
            if not tool_calls:
                last_thought = str(getattr(ai_msg, "content", "") or "").strip()
                break
            for call in tool_calls:
                if call.get("name") != search_tool.name:
                    messages.append(ToolMessage(content="Unknown tool", tool_call_id=call.get("id", "call_0")))
                    continue
                output = str(search_tool.invoke(call.get("args", {})))
                new_parts = [p for p in output.split("\n\n---\n\n") if p and p not in seen_chunks]
                seen_chunks.extend(new_parts)
                tool_reply = (
                    "\n\n---\n\n".join(new_parts)
                    if new_parts
                    else "All matching chunks were already retrieved in an earlier step. Stop calling tools and summarize."
                )
                messages.append(ToolMessage(content=tool_reply, tool_call_id=call.get("id", "call_0")))

        context = "\n\n---\n\n".join(seen_chunks) or "(no RAG context retrieved)"
        notes = "\n\n".join(p for p in [extra_instructions, f"AGENT NOTES:\n{last_thought}" if last_thought else ""] if p)
        try:
            msgs = _diff_messages(numbered_chunk, context, notes, system_prompt=diff_prompt)
            return validate_diff_json(invoke_diff_llm(llm, msgs))
        except GuardrailValidationError as exc:
            if self.strict_guardrails:
                raise
            logger.warning("ReAct dropping unparsable chunk output: %s", exc)
            return []
