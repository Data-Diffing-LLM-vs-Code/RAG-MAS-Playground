from dataclasses import dataclass, field
import json
import logging
import operator
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from rag import RERANK_TOP_N, XMLRagPipeline

from mas.behaviors import PEVBehavior, ReActBehavior, SinglePassBehavior, invoke_diff_llm, run_optional_tool_step
from mas.models import (
    CriticVerdict,
    DiffConflict,
    GuardrailValidationError,
    attach_line_numbers,
    deduplicate_diffs,
    detect_conflicts,
    validate_diff_json,
)
from mas.prompts import CRITIC_SYSTEM_PROMPT, DIFF_SYSTEM_PROMPT, TOOL_RETRIEVAL_PROMPT, VERIFIER_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def _compact_memory(processed: int, last_xpath: str, scratchpad: list[dict]) -> str:
    recent = ", ".join(f"line {d['line']} ({d['type']})" for d in scratchpad[-5:]) or "none"
    return (
        f"Working memory: {processed} chunk(s) processed (last XPath: {last_xpath or '/'}). "
        f"Recent boundary diffs: {recent}. Do not duplicate already-recorded changes."
    )


def _save_scratchpad(path: Path | None, scratchpad: list[dict]) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(scratchpad, indent=2, ensure_ascii=False), encoding="utf-8")


def _invoke_critic(llm: Any, messages: list[Any]) -> CriticVerdict:
    try:
        res = llm.with_structured_output(CriticVerdict, method="json_schema").invoke(messages)
        return res if isinstance(res, CriticVerdict) else CriticVerdict.model_validate(res)
    except NotImplementedError:
        resp = llm.invoke(messages)
        return CriticVerdict.model_validate_json(resp.content if hasattr(resp, "content") else str(resp))
    except Exception as exc:
        logger.warning("Critic verdict failed (%s); accepting current diff.", exc)
        return CriticVerdict(accepted=True, critique="")


# ---------------------------------------------------------------------------
# 1. Single-Agent Topology (Scratchpad + Context Compaction)
# ---------------------------------------------------------------------------


class _SingleState(TypedDict):
    chunks: list[Document]
    lines_a: list[str]
    target_xml: str | None
    idx: int
    scratchpad: list[dict]
    memory: str
    final_diffs: list[dict]


@dataclass
class SingleAgentTopology:
    """Sequential Single-Agent LangGraph with Scratchpad and Context Compaction."""

    scratchpad_path: str | Path | None = None

    def run(
        self,
        pipeline: XMLRagPipeline,
        llm: Any,
        behavior: SinglePassBehavior | PEVBehavior | ReActBehavior,
        source_xml: str,
        doc_id: str | None = None,
        target_xml: str | None = None,
        source_chunks: list[Document] | None = None,
        diff_prompt: str = DIFF_SYSTEM_PROMPT,
    ) -> list[dict]:
        scratchpad_file = Path(self.scratchpad_path) if self.scratchpad_path else None

        def step_node(state: _SingleState) -> dict:
            idx = state["idx"]
            chunk = state["chunks"][idx]
            numbered = attach_line_numbers(chunk, state["lines_a"])
            diffs = behavior.diff_chunk(
                pipeline, llm, chunk, numbered, state["lines_a"], doc_id, state["target_xml"], state["memory"], diff_prompt=diff_prompt
            )
            scratchpad = [*state["scratchpad"], *diffs]
            _save_scratchpad(scratchpad_file, scratchpad)
            memory = _compact_memory(idx + 1, str(chunk.metadata.get("xpath", "")), scratchpad)
            return {"idx": idx + 1, "scratchpad": scratchpad, "memory": memory}

        def finalize_node(state: _SingleState) -> dict:
            return {"final_diffs": deduplicate_diffs(state["scratchpad"])}

        route = lambda s: "step" if s["idx"] < len(s["chunks"]) else "finalize"
        g = StateGraph(_SingleState)
        g.add_node("step", step_node)
        g.add_node("finalize", finalize_node)
        g.add_conditional_edges(START, route, {"step": "step", "finalize": "finalize"})
        g.add_conditional_edges("step", route, {"step": "step", "finalize": "finalize"})
        g.add_edge("finalize", END)

        chunks = source_chunks if source_chunks is not None else pipeline.chunk(source_xml, doc_id="file_a")
        res = g.compile().invoke(
            {"chunks": chunks, "lines_a": source_xml.splitlines(), "target_xml": target_xml, "idx": 0, "scratchpad": [], "memory": "", "final_diffs": []}
        )
        return res["final_diffs"]


# ---------------------------------------------------------------------------
# 2. Generator-Critic Topology (Per-Chunk Critique & Repair)
# ---------------------------------------------------------------------------


class _GenCriticState(TypedDict):
    chunks: list[Document]
    lines_a: list[str]
    target_xml: str | None
    idx: int
    numbered: str
    proposal: list[dict]
    critique: str
    accepted: bool
    round_num: int
    scratchpad: list[dict]
    memory: str
    final_diffs: list[dict]


@dataclass
class GeneratorCriticTopology:
    """Cyclic Generator <-> Critic LangGraph (matching fig:generator-critic)."""

    max_rounds: int = 2
    critic_tool_calls: int = 1
    critic_llm: Any = None
    scratchpad_path: str | Path | None = None
    critic_prompt: str = CRITIC_SYSTEM_PROMPT
    tool_retrieval_prompt: str = TOOL_RETRIEVAL_PROMPT

    def run(
        self,
        pipeline: XMLRagPipeline,
        llm: Any,
        behavior: SinglePassBehavior | PEVBehavior | ReActBehavior,
        source_xml: str,
        doc_id: str | None = None,
        target_xml: str | None = None,
        source_chunks: list[Document] | None = None,
        diff_prompt: str = DIFF_SYSTEM_PROMPT,
    ) -> list[dict]:
        critic_model = self.critic_llm or llm
        scratchpad_file = Path(self.scratchpad_path) if self.scratchpad_path else None

        def generate_node(state: _GenCriticState) -> dict:
            chunk = state["chunks"][state["idx"]]
            numbered = state["numbered"] or attach_line_numbers(chunk, state["lines_a"])
            extra = "\n\n".join(p for p in [state["memory"], f"CRITIC FEEDBACK:\n{state['critique']}" if state["critique"] else ""] if p)
            proposal = behavior.diff_chunk(
                pipeline, llm, chunk, numbered, state["lines_a"], doc_id, state["target_xml"], extra, diff_prompt=diff_prompt
            )
            return {"numbered": numbered, "proposal": proposal, "round_num": state["round_num"] + 1}

        def critique_node(state: _GenCriticState) -> dict:
            chunk = state["chunks"][state["idx"]]
            rag_ctx = pipeline.format_context(pipeline.search(chunk, top_n=RERANK_TOP_N, doc_id=doc_id))
            extra_rag = run_optional_tool_step(
                critic_model, pipeline, state["numbered"], rag_ctx, doc_id, self.critic_tool_calls, RERANK_TOP_N,
                prompt=self.tool_retrieval_prompt,
            )
            if extra_rag:
                rag_ctx = f"{rag_ctx}\n\n---- ADDITIONAL RAG ----\n{extra_rag}"
            msgs = [
                SystemMessage(content=self.critic_prompt),
                HumanMessage(
                    content=f"---- FILE A ----\n{state['numbered']}\n\n---- FILE B ----\n{rag_ctx}\n\n---- PROPOSAL ----\n{json.dumps(state['proposal'], indent=2)}"
                ),
            ]
            verdict = _invoke_critic(critic_model, msgs)
            return {"accepted": verdict.accepted, "critique": verdict.critique}

        def save_node(state: _GenCriticState) -> dict:
            idx = state["idx"]
            scratchpad = [*state["scratchpad"], *state["proposal"]]
            _save_scratchpad(scratchpad_file, scratchpad)
            memory = _compact_memory(idx + 1, str(state["chunks"][idx].metadata.get("xpath", "")), scratchpad)
            return {"idx": idx + 1, "numbered": "", "proposal": [], "critique": "", "accepted": False, "round_num": 0, "scratchpad": scratchpad, "memory": memory}

        def finalize_node(state: _GenCriticState) -> dict:
            return {"final_diffs": deduplicate_diffs(state["scratchpad"])}

        route_next = lambda s: "generate" if s["idx"] < len(s["chunks"]) else "finalize"
        route_critic = lambda s: "save" if (s["accepted"] or s["round_num"] >= self.max_rounds) else "generate"

        g = StateGraph(_GenCriticState)
        g.add_node("generate", generate_node)
        g.add_node("critique", critique_node)
        g.add_node("save", save_node)
        g.add_node("finalize", finalize_node)
        g.add_conditional_edges(START, route_next, {"generate": "generate", "finalize": "finalize"})
        g.add_edge("generate", "critique")
        g.add_conditional_edges("critique", route_critic, {"generate": "generate", "save": "save"})
        g.add_conditional_edges("save", route_next, {"generate": "generate", "finalize": "finalize"})
        g.add_edge("finalize", END)

        chunks = source_chunks if source_chunks is not None else pipeline.chunk(source_xml, doc_id="file_a")
        res = g.compile().invoke(
            {
                "chunks": chunks, "lines_a": source_xml.splitlines(), "target_xml": target_xml,
                "idx": 0, "numbered": "", "proposal": [], "critique": "", "accepted": False,
                "round_num": 0, "scratchpad": [], "memory": "", "final_diffs": [],
            }
        )
        return res["final_diffs"]


# ---------------------------------------------------------------------------
# 3. Orchestrator-Worker-Synthesizer Topology (Parallel Fan-Out / Fan-In)
# ---------------------------------------------------------------------------


class _WorkerInput(TypedDict):
    chunk: Document
    lines_a: list[str]
    target_xml: str | None


class _OrchState(TypedDict):
    chunks: list[Document]
    lines_a: list[str]
    target_xml: str | None
    blackboard: Annotated[list[dict], operator.add]
    clean_items: list[dict]
    conflicts: list[DiffConflict]
    resolved_items: list[dict]
    final_diffs: list[dict]


@dataclass
class OrchestratorWorkerTopology:
    """Parallel Orchestrator -> Workers -> Aggregator -> optional Verifier LangGraph (fig:orchestrator-worker-synthesizer)."""

    max_concurrency: int = 4
    verifier_llm: Any = None
    strict_guardrails: bool = False
    verifier_prompt: str = VERIFIER_SYSTEM_PROMPT

    def run(
        self,
        pipeline: XMLRagPipeline,
        llm: Any,
        behavior: SinglePassBehavior | PEVBehavior | ReActBehavior,
        source_xml: str,
        doc_id: str | None = None,
        target_xml: str | None = None,
        source_chunks: list[Document] | None = None,
        diff_prompt: str = DIFF_SYSTEM_PROMPT,
    ) -> list[dict]:
        verifier_model = self.verifier_llm or llm

        def dispatch(state: _OrchState):
            if not state["chunks"]:
                return "aggregator"
            return [Send("worker", {"chunk": c, "lines_a": state["lines_a"], "target_xml": state["target_xml"]}) for c in state["chunks"]]

        def worker_node(state: _WorkerInput) -> dict:
            numbered = attach_line_numbers(state["chunk"], state["lines_a"])
            return {
                "blackboard": behavior.diff_chunk(
                    pipeline, llm, state["chunk"], numbered, state["lines_a"], doc_id, state["target_xml"], diff_prompt=diff_prompt
                )
            }

        def aggregator_node(state: _OrchState) -> dict:
            clean, conflicts = detect_conflicts(state["blackboard"])
            return {"clean_items": clean, "conflicts": conflicts}

        def verifier_node(state: _OrchState) -> dict:
            lines_a = state["lines_a"]
            blocks, queries = [], []
            for i, conflict in enumerate(state["conflicts"], start=1):
                snippets = [f"Line {it['line']}: {lines_a[int(it['line']) - 1].strip()}" for it in conflict.items if 1 <= int(it["line"]) <= len(lines_a)]
                queries.extend(v for it in conflict.items for v in (it.get("oldValue"), it.get("newValue")) if v)
                blocks.append(f"Conflict {i}: {conflict.reason}\n" + "\n".join(dict.fromkeys(snippets)) + "\n" + json.dumps(conflict.items, indent=2))

            q = "\n".join(dict.fromkeys(queries))
            rag_ctx = pipeline.format_context(pipeline.search(q, top_n=RERANK_TOP_N, doc_id=doc_id)) if q else ""
            msgs = [
                SystemMessage(content=self.verifier_prompt),
                HumanMessage(content="---- CONFLICTS ----\n" + "\n\n".join(blocks) + f"\n\n---- FILE B ----\n{rag_ctx}"),
            ]
            try:
                resolved = validate_diff_json(invoke_diff_llm(verifier_model, msgs))
            except GuardrailValidationError as exc:
                if self.strict_guardrails:
                    raise
                logger.warning("Verifier output unparsable; dropping conflicted items: %s", exc)
                resolved = []
            return {"resolved_items": resolved}

        def finalize_node(state: _OrchState) -> dict:
            return {"final_diffs": deduplicate_diffs([*state["clean_items"], *state["resolved_items"]])}

        g = StateGraph(_OrchState)
        g.add_node("orchestrator", lambda s: {})
        g.add_node("worker", worker_node)
        g.add_node("aggregator", aggregator_node)
        g.add_node("verifier", verifier_node)
        g.add_node("finalize", finalize_node)
        g.add_edge(START, "orchestrator")
        g.add_conditional_edges("orchestrator", dispatch, ["worker", "aggregator"])
        g.add_edge("worker", "aggregator")
        g.add_conditional_edges("aggregator", lambda s: "verifier" if s["conflicts"] else "finalize", {"verifier": "verifier", "finalize": "finalize"})
        g.add_edge("verifier", "finalize")
        g.add_edge("finalize", END)

        chunks = source_chunks if source_chunks is not None else pipeline.chunk(source_xml, doc_id="file_a")
        res = g.compile().invoke(
            {"chunks": chunks, "lines_a": source_xml.splitlines(), "target_xml": target_xml, "blackboard": [], "clean_items": [], "conflicts": [], "resolved_items": [], "final_diffs": []},
            config={"max_concurrency": self.max_concurrency},
        )
        return res["final_diffs"]


# ---------------------------------------------------------------------------
# Simple Facade combining any 3x3 Topology x Behavior objects
# ---------------------------------------------------------------------------


@dataclass
class XmlDiffHarness:
    """Facade combining a configured Topology object with a configured Behavior object."""

    pipeline: XMLRagPipeline
    llm: Any
    topology: SingleAgentTopology | GeneratorCriticTopology | OrchestratorWorkerTopology = field(
        default_factory=OrchestratorWorkerTopology
    )
    behavior: SinglePassBehavior | PEVBehavior | ReActBehavior = field(default_factory=PEVBehavior)
    doc_id: str | None = "file_b"
    diff_prompt: str = DIFF_SYSTEM_PROMPT

    def run_diffs(self, source_xml: str, target_xml: str | None = None, source_chunks: list[Document] | None = None) -> list[dict]:
        return self.topology.run(
            pipeline=self.pipeline,
            llm=self.llm,
            behavior=self.behavior,
            source_xml=source_xml,
            doc_id=self.doc_id,
            target_xml=target_xml,
            source_chunks=source_chunks,
            diff_prompt=self.diff_prompt,
        )

    def run(self, source_xml: str, target_xml: str | None = None, source_chunks: list[Document] | None = None) -> str:
        return json.dumps(self.run_diffs(source_xml, target_xml, source_chunks), indent=2, ensure_ascii=False)
