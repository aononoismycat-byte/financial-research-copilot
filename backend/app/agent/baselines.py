"""Comparable evaluation systems sharing the exact same corpus, retriever, model,
financial tools, and citation formatting.

Three configurations are exposed through an internal evaluation interface
(without changing the production ``/api/agent/*`` endpoints):

* **A — ``naive_rag``** (``NaiveRAGSystem``):
  ``User Query -> Single Retrieval -> LLM Answer -> Citation Formatting``.
  No LangGraph planning, no financial tools, no reflection, no query refinement,
  no retry loops.
* **B — ``rag_tools``** (``RAGWithToolsSystem``):
  ``User Query -> Single Retrieval -> Financial Calculation / Verification -> Final Answer``.
  Reuses ``CALCULATOR_TOOLS``, ``execute_tool_call``, and ``ResearchAgent._ground``
  (value, currency, and stated-% consistency checks). No planning, no reflection,
  no additional retrieval rounds.
* **C — ``full_agent``** (``FullAgentSystem``):
  Wraps ``ResearchAgent`` (full 7-node LangGraph workflow with adaptive routing
  explicitly disabled) while recording retrieval latency and token usage on the
  same ``EvalRunResult`` schema.
* **D — ``adaptive_agent``** (``AdaptiveAgentSystem``):
  Wraps ``ResearchAgent`` with ``agent_adaptive_routing=True`` (9-node Adaptive
  Routing graph: zero-LLM triage + Fast-Path + deterministic Fast Gate with
  automatic escalation into reflection and self-correcting retries).

Shared post-processing across A, B and C (explicitly documented for fair
evaluation):
* ``validate_citations`` / ``build_citations`` for ``[E#]`` resolution
* ``unverified_numbers`` warning generation (telemetry only; does not alter text)
"""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.agent import heuristics
from app.agent.citations import build_citations, unverified_numbers, validate_citations
from app.agent.graph import MAX_TOOL_CALLS, ResearchAgent
from app.agent.models import ExtractiveResearchModel, ResearchModel
from app.agent.schemas import DraftAnswer, Evidence, FinalAnswer, TraceEvent
from app.config import Settings
from app.retrieval.retriever import HybridRetriever, RetrievedChunk
from app.tools.calculator_tools import execute_tool_call
from app.tools.financial import CalculationResult

log = logging.getLogger(__name__)

SystemId = Literal["naive_rag", "rag_tools", "full_agent", "adaptive_agent"]


class EvalRunResult(BaseModel):
    """Unified output emitted by A, B, C, and D for apples-to-apples benchmarking."""

    system: SystemId
    answer: FinalAnswer
    evidence: list[Evidence] = Field(default_factory=list)
    retrieval_rounds: int = 0
    retrieval_latency_s: float = 0.0
    total_latency_s: float = 0.0
    llm_calls: int = 0
    route_mode: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    trace: list[TraceEvent] = Field(default_factory=list)
    error: str | None = None


def _hits_to_evidence(hits: list[RetrievedChunk], docs: list[dict[str, Any]], query: str) -> list[Evidence]:
    by_id = {d["id"]: d for d in docs}
    out: list[Evidence] = []
    for idx, h in enumerate(hits, start=1):
        d = by_id.get(h.document_id, {})
        out.append(
            Evidence(
                id=f"E{idx}",
                chunk_id=h.chunk_id,
                document_id=h.document_id,
                document_name=d.get("original_name", h.document_id),
                company=d.get("company"),
                fiscal_year=d.get("fiscal_year"),
                page=h.page,
                text=h.text,
                score=h.score,
                query=query,
                round=1,
            )
        )
    return out


def _compose_baseline_answer(
    draft: DraftAnswer,
    question: str,
    evidence: list[Evidence],
    calcs: list[CalculationResult],
    model: ResearchModel,
    warnings: list[str],
) -> FinalAnswer:
    """Shared deterministic citation formatting & calculation table rendering."""
    direct, ids1, bad1 = validate_citations(draft.direct_answer.strip(), evidence)
    analysis, ids2, bad2 = validate_citations(draft.analysis.strip(), evidence)
    cited = list(dict.fromkeys(ids1 + ids2))
    if bad1 or bad2:
        warnings.append(f"Removed citations to non-existent evidence: {', '.join(sorted(set(bad1 + bad2)))}")
    status = draft.status
    if status == "answered" and not cited:
        status = "partial"
        warnings.append("The answer contained no valid citations; treat it as unverified.")

    limitations: list[str] = []
    if draft.uncertainty:
        limitations.append(draft.uncertainty.strip())

    if model.mode == "llm":
        unver = unverified_numbers(f"{direct}\n{analysis}", evidence, [c for c in calcs if c.grounded], question)
        if unver:
            warnings.append(
                "Figures not found verbatim in evidence or calculator output (verify manually): " + ", ".join(unver)
            )

    for c in calcs:
        if c.ok and not c.grounded:
            warnings.append(f"Calculation '{c.metric}' was rejected by verification: " + "; ".join(c.grounding_notes))

    md = [f"**Answer.** {direct}"]
    ok_calcs = [c for c in calcs if c.ok and c.grounded]
    if ok_calcs:
        md.append("\n**Calculations (deterministic Python tools)**")
        for c in ok_calcs:
            ins = "; ".join(f"{i.period or i.label}: {i.value:g} {i.unit}" for i in c.inputs)
            src = "".join(f"[{e}]" for e in c.evidence_ids if any(ev.id == e for ev in evidence))
            md.append(f"- {c.metric or c.tool}: **{c.display}** — inputs {ins} {src}  \n  formula: `{c.formula}`")
    for c in calcs:
        if not c.ok:
            limitations.append(f"Calculation '{c.metric or c.tool}' could not be performed: {c.error}")
        elif not c.grounded:
            limitations.append(
                f"Calculation '{c.metric or c.tool}' ({c.display}) is NOT reported as a result because its inputs "
                f"failed evidence verification."
            )
    if analysis:
        md.append(f"\n**Analysis**\n{analysis}")
    if limitations:
        md.append("\n**Limitations**\n" + "\n".join(f"- {x}" for x in limitations))

    all_text = "\n".join([direct, analysis] + [f"[{e}]" for c in ok_calcs for e in c.evidence_ids])
    _, all_ids, _ = validate_citations(all_text, evidence)
    citations = build_citations(f"{direct}\n{analysis}", all_ids, evidence)
    return FinalAnswer(
        status=status,
        answer_markdown="\n".join(md),
        direct_answer=direct,
        analysis=analysis,
        citations=citations,
        calculations=calcs,
        limitations=limitations,
        warnings=list(dict.fromkeys(warnings)),
        mode=model.mode,
        model=model.model_name,
    )


def _no_evidence_answer(model: ResearchModel, warnings: list[str]) -> FinalAnswer:
    return FinalAnswer(
        status="insufficient_evidence",
        direct_answer="I could not find information in the selected documents that answers this question.",
        answer_markdown=(
            "**I could not confirm an answer from the selected documents.** No relevant passages were "
            "retrieved, so no figures or conclusions are reported."
        ),
        limitations=["No relevant evidence retrieved."],
        warnings=warnings,
        mode=model.mode,
        model=model.model_name,
    )


class _TimedRetriever:
    """Transparent proxy measuring total retrieval time without altering search behavior."""

    def __init__(self, inner: HybridRetriever):
        self._inner = inner
        self.total_s = 0.0

    def search(self, query: str, doc_ids: list[str], top_k: int | None = None) -> list[RetrievedChunk]:
        t0 = time.monotonic()
        try:
            return self._inner.search(query, doc_ids, top_k=top_k)
        finally:
            self.total_s += time.monotonic() - t0


class NaiveRAGSystem:
    """Configuration A: Single retrieval -> single LLM answer -> citation formatting."""

    system_id: SystemId = "naive_rag"

    def __init__(self, model: ResearchModel, retriever: HybridRetriever, settings: Settings):
        self.model = model
        self.retriever = retriever
        self.settings = settings

    def run(self, question: str, documents: list[dict[str, Any]]) -> EvalRunResult:
        t0 = time.monotonic()
        self.model.reset_usage()
        doc_ids = [d["id"] for d in documents]
        warnings: list[str] = []
        trace: list[TraceEvent] = []

        rt0 = time.monotonic()
        hits = self.retriever.search(question, doc_ids, top_k=self.settings.retrieval_top_k)
        retrieval_s = time.monotonic() - rt0
        evidence = _hits_to_evidence(hits, documents, question)
        trace.append(
            TraceEvent(
                node="retrieve_evidence",
                title="Single retrieval (Naive RAG)",
                detail=f"top_k={self.settings.retrieval_top_k}: {len(evidence)} passage(s)",
                data={"evidence": [{"id": e.id, "document": e.document_name, "page": e.page} for e in evidence]},
            )
        )

        if not evidence:
            final = _no_evidence_answer(self.model, warnings)
            return EvalRunResult(
                system=self.system_id,
                answer=final,
                evidence=[],
                retrieval_rounds=1,
                retrieval_latency_s=round(retrieval_s, 4),
                total_latency_s=round(time.monotonic() - t0, 4),
                llm_calls=0,
                trace=trace,
            )

        llm_calls = 1 if self.model.mode == "llm" else 0
        error: str | None = None
        try:
            draft = self.model.answer_naive(question, evidence)
        except Exception as exc:
            log.warning("naive_rag answer failed: %s", exc)
            error = f"{type(exc).__name__}: {exc}"
            warnings.append(f"Answer generation failed ({type(exc).__name__}); showing extractive fallback.")
            draft = ExtractiveResearchModel().answer_naive(question, evidence)

        final = _compose_baseline_answer(draft, question, evidence, [], self.model, warnings)
        trace.append(TraceEvent(node="final_answer", title="Composed answer (Naive RAG)", detail=f"status={final.status}"))
        usage = self.model.usage_snapshot().as_optional_dict()
        return EvalRunResult(
            system=self.system_id,
            answer=final,
            evidence=evidence,
            retrieval_rounds=1,
            retrieval_latency_s=round(retrieval_s, 4),
            total_latency_s=round(time.monotonic() - t0, 4),
            llm_calls=llm_calls,
            trace=trace,
            error=error,
            **usage,
        )


class RAGWithToolsSystem:
    """Configuration B: Single retrieval -> financial calculation/verification -> final answer.

    Reuses the exact calculator tools and grounding logic from ``ResearchAgent``
    but performs NO LangGraph planning, NO reflection, and NO retry loops.
    """

    system_id: SystemId = "rag_tools"

    def __init__(self, model: ResearchModel, retriever: HybridRetriever, settings: Settings):
        self.model = model
        self.retriever = retriever
        self.settings = settings

    def run(self, question: str, documents: list[dict[str, Any]]) -> EvalRunResult:
        t0 = time.monotonic()
        self.model.reset_usage()
        doc_ids = [d["id"] for d in documents]
        warnings: list[str] = []
        trace: list[TraceEvent] = []
        llm_calls = 0

        rt0 = time.monotonic()
        hits = self.retriever.search(question, doc_ids, top_k=self.settings.retrieval_top_k)
        retrieval_s = time.monotonic() - rt0
        evidence = _hits_to_evidence(hits, documents, question)
        trace.append(
            TraceEvent(
                node="retrieve_evidence",
                title="Single retrieval (RAG + Tools)",
                detail=f"top_k={self.settings.retrieval_top_k}: {len(evidence)} passage(s)",
                data={"evidence": [{"id": e.id, "document": e.document_name, "page": e.page} for e in evidence]},
            )
        )

        if not evidence:
            final = _no_evidence_answer(self.model, warnings)
            return EvalRunResult(
                system=self.system_id,
                answer=final,
                evidence=[],
                retrieval_rounds=1,
                retrieval_latency_s=round(retrieval_s, 4),
                total_latency_s=round(time.monotonic() - t0, 4),
                llm_calls=0,
                trace=trace,
            )

        # Deterministic rule check (no LLM planning call) to decide whether to invoke calculators.
        analysis = heuristics.heuristic_analysis(question, documents)
        calcs: list[CalculationResult] = []
        error: str | None = None
        if analysis.needs_calculation:
            by_id = {e.id: e for e in evidence}
            try:
                llm_calls += 1 if self.model.mode == "llm" else 0
                tool_calls, note = self.model.request_calculations(question, analysis, evidence, MAX_TOOL_CALLS)
            except Exception as exc:
                log.warning("rag_tools calculation failed: %s", exc)
                warnings.append(f"Calculation step failed ({type(exc).__name__}: {exc}).")
                tool_calls, note = [], ""
            for call in tool_calls[:MAX_TOOL_CALLS]:
                res = execute_tool_call(call["name"], call.get("args", {}))
                ResearchAgent._ground(res, by_id)
                calcs.append(res)
            trace.append(
                TraceEvent(
                    node="calculate",
                    title=f"Executed {len(calcs)} calculator tool call(s)",
                    detail=note or f"{sum(1 for c in calcs if c.ok and c.grounded)}/{len(calcs)} grounded",
                    data={"results": [c.model_dump() for c in calcs]},
                )
            )

        try:
            llm_calls += 1 if self.model.mode == "llm" else 0
            draft = self.model.answer(question, analysis, evidence, calcs, reflection=None)
        except Exception as exc:
            log.warning("rag_tools answer failed: %s", exc)
            error = f"{type(exc).__name__}: {exc}"
            warnings.append(f"Answer generation failed ({type(exc).__name__}); showing extractive fallback.")
            draft = ExtractiveResearchModel().answer(question, analysis, evidence, calcs, reflection=None)

        final = _compose_baseline_answer(draft, question, evidence, calcs, self.model, warnings)
        trace.append(TraceEvent(node="final_answer", title="Composed answer (RAG + Tools)", detail=f"status={final.status}"))
        usage = self.model.usage_snapshot().as_optional_dict()
        return EvalRunResult(
            system=self.system_id,
            answer=final,
            evidence=evidence,
            retrieval_rounds=1,
            retrieval_latency_s=round(retrieval_s, 4),
            total_latency_s=round(time.monotonic() - t0, 4),
            llm_calls=llm_calls,
            trace=trace,
            error=error,
            **usage,
        )


class FullAgentSystem:
    """Configuration C: Full LangGraph Financial Research Agent (unchanged)."""

    system_id: SystemId = "full_agent"

    def __init__(self, model: ResearchModel, retriever: HybridRetriever, settings: Settings):
        self.model = model
        self.retriever = retriever
        self.settings = settings.model_copy(update={"agent_adaptive_routing": False})

    def run(self, question: str, documents: list[dict[str, Any]]) -> EvalRunResult:
        t0 = time.monotonic()
        self.model.reset_usage()
        timed = _TimedRetriever(self.retriever)
        agent = ResearchAgent(self.model, timed, self.settings)  # type: ignore[arg-type]
        error: str | None = None
        try:
            state = agent.run(question, documents)
            final = state["final"]
            evidence = state.get("evidence", [])
            rounds = state.get("retrieval_round", 0)
            llm_calls = state.get("llm_calls", 0)
            trace = state.get("trace", [])
        except Exception as exc:
            log.exception("full_agent run failed")
            error = f"{type(exc).__name__}: {exc}"
            final = FinalAnswer(
                status="error",
                answer_markdown=f"**Error.** Agent run failed: {error}",
                warnings=[error],
                mode=self.model.mode,
                model=self.model.model_name,
            )
            evidence, rounds, llm_calls, trace = [], 0, 0, []

        usage = self.model.usage_snapshot().as_optional_dict()
        return EvalRunResult(
            system=self.system_id,
            answer=final,
            evidence=evidence,
            retrieval_rounds=rounds,
            retrieval_latency_s=round(timed.total_s, 4),
            total_latency_s=round(time.monotonic() - t0, 4),
            llm_calls=llm_calls,
            trace=trace,
            error=error,
            **usage,
        )


class AdaptiveAgentSystem:
    """Configuration D: Adaptive-routed LangGraph Financial Research Agent."""

    system_id: SystemId = "adaptive_agent"

    def __init__(self, model: ResearchModel, retriever: HybridRetriever, settings: Settings):
        self.model = model
        self.retriever = retriever
        self.settings = settings.model_copy(update={"agent_adaptive_routing": True})

    def run(self, question: str, documents: list[dict[str, Any]]) -> EvalRunResult:
        t0 = time.monotonic()
        self.model.reset_usage()
        timed = _TimedRetriever(self.retriever)
        agent = ResearchAgent(self.model, timed, self.settings)  # type: ignore[arg-type]
        error: str | None = None
        route_mode: str | None = None
        try:
            state = agent.run(question, documents)
            final = state["final"]
            evidence = state.get("evidence", [])
            rounds = state.get("retrieval_round", 0)
            llm_calls = state.get("llm_calls", 0)
            trace = state.get("trace", [])
            raw_route = state.get("route_mode")
            route_mode = "fast_escalated" if (raw_route == "fast" and state.get("escalated")) else raw_route
        except Exception as exc:
            log.exception("adaptive_agent run failed")
            error = f"{type(exc).__name__}: {exc}"
            final = FinalAnswer(
                status="error",
                answer_markdown=f"**Error.** Agent run failed: {error}",
                warnings=[error],
                mode=self.model.mode,
                model=self.model.model_name,
            )
            evidence, rounds, llm_calls, trace = [], 0, 0, []

        usage = self.model.usage_snapshot().as_optional_dict()
        return EvalRunResult(
            system=self.system_id,
            answer=final,
            evidence=evidence,
            retrieval_rounds=rounds,
            retrieval_latency_s=round(timed.total_s, 4),
            total_latency_s=round(time.monotonic() - t0, 4),
            llm_calls=llm_calls,
            route_mode=route_mode,
            trace=trace,
            error=error,
            **usage,
        )


def run_eval_system(
    system: SystemId,
    question: str,
    documents: list[dict[str, Any]],
    model: ResearchModel,
    retriever: HybridRetriever,
    settings: Settings,
) -> EvalRunResult:
    """Internal evaluation entry point for A (naive_rag), B (rag_tools), C (full_agent), D (adaptive_agent)."""
    if system == "naive_rag":
        return NaiveRAGSystem(model, retriever, settings).run(question, documents)
    if system == "rag_tools":
        return RAGWithToolsSystem(model, retriever, settings).run(question, documents)
    if system == "full_agent":
        return FullAgentSystem(model, retriever, settings).run(question, documents)
    if system == "adaptive_agent":
        return AdaptiveAgentSystem(model, retriever, settings).run(question, documents)
    raise ValueError(f"Unknown evaluation system: {system!r}")
