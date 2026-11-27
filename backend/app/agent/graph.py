"""LangGraph Financial Research Agent.

Default 7-node graph (``agent_adaptive_routing=False``; conditional edges marked with ?):

    START -> analyze_question -> plan_research -> retrieve_evidence
    retrieve_evidence ?-> calculate        (question needs a calculation)
                      ?-> reflect          (otherwise)
    calculate -> reflect
    reflect ?-> final_answer               (evidence sufficient / budget exhausted)
            ?-> refine_queries             (insufficient and retries left, max 2)
    refine_queries ?-> retrieve_evidence   (new queries available)
                   ?-> final_answer        (nothing new to search)
    final_answer -> END

Adaptive 9-node graph (``agent_adaptive_routing=True``):

    START -> route_query
    route_query ?-> fast_plan              (clean single-doc lookup / calc / qualitative)
                ?-> analyze_question       (multi-doc, comparison, future year, quarter, unknown entity)
    fast_plan -> retrieve_evidence
    analyze_question -> plan_research -> retrieve_evidence
    retrieve_evidence ?-> calculate        (question needs a calculation)
                      ?-> final_answer     (fast path + Fast Gate passed)
                      ?-> reflect          (deep path, qualitative, or Fast Gate failed -> escalate)
    calculate ?-> final_answer             (fast path + all calcs grounded & no temporal gaps)
              ?-> reflect                  (ungrounded/failed calc or deep path -> escalate & retry)
    reflect ?-> final_answer | refine_queries
    refine_queries ?-> retrieve_evidence | final_answer
    final_answer -> END

The loop / reflection pattern is adapted from
google-gemini/gemini-fullstack-langgraph-quickstart (Apache-2.0); the
financial nodes, adaptive routing, calculator tool-calling, grounding checks
and document retrieval are original to this project.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from app.agent import heuristics
from app.agent.citations import build_citations, unverified_numbers, validate_citations
from app.agent.models import ResearchModel
from app.agent.schemas import (
    DraftAnswer,
    Evidence,
    FinalAnswer,
    QuestionAnalysis,
    ReflectionResult,
    SearchTask,
    TraceEvent,
)
from app.agent.state import ResearchState
from app.config import Settings
from app.retrieval.retriever import HybridRetriever
from app.tools.calculator_tools import execute_tool_call
from app.tools.consistency import change_conflict
from app.tools.financial import CalculationResult, currencies_in_text, parse_unit, value_in_text

log = logging.getLogger(__name__)

MAX_PLAN_TASKS = 5
MAX_TOOL_CALLS = 4


def _ev(node: str, title: str, detail: str = "", **data: Any) -> list[TraceEvent]:
    return [TraceEvent(node=node, title=title, detail=detail, data=data)]


class ResearchAgent:
    def __init__(self, model: ResearchModel, retriever: HybridRetriever, settings: Settings):
        self.model = model
        self.retriever = retriever
        self.settings = settings
        self.graph = self._build()

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(ResearchState)
        g.add_node("analyze_question", self.analyze_question)
        g.add_node("plan_research", self.plan_research)
        g.add_node("retrieve_evidence", self.retrieve_evidence)
        g.add_node("calculate", self.calculate)
        g.add_node("reflect", self.reflect)
        g.add_node("refine_queries", self.refine_queries)
        g.add_node("final_answer", self.final_answer)

        if self.settings.agent_adaptive_routing:
            g.add_node("route_query", self.route_query)
            g.add_node("fast_plan", self.fast_plan)
            g.add_edge(START, "route_query")
            g.add_conditional_edges("route_query", self.route_after_triage, ["fast_plan", "analyze_question"])
            g.add_edge("fast_plan", "retrieve_evidence")
            g.add_edge("analyze_question", "plan_research")
            g.add_edge("plan_research", "retrieve_evidence")
            g.add_conditional_edges(
                "retrieve_evidence", self.route_after_retrieval, ["calculate", "final_answer", "reflect"]
            )
            g.add_conditional_edges("calculate", self.route_after_calculate, ["final_answer", "reflect"])
        else:
            g.add_edge(START, "analyze_question")
            g.add_edge("analyze_question", "plan_research")
            g.add_edge("plan_research", "retrieve_evidence")
            g.add_conditional_edges("retrieve_evidence", self.route_after_retrieval, ["calculate", "reflect"])
            g.add_edge("calculate", "reflect")

        g.add_conditional_edges("reflect", self.route_after_reflection, ["refine_queries", "final_answer"])
        g.add_conditional_edges("refine_queries", self.route_after_refine, ["retrieve_evidence", "final_answer"])
        g.add_edge("final_answer", END)
        return g.compile(name="financial-research-agent")

    # ------------------------------------------------------------------ helpers
    def _budget_left(self, state: ResearchState) -> bool:
        return state.get("llm_calls", 0) < self.settings.agent_max_llm_calls

    def _uses_llm(self) -> int:
        return 1 if self.model.mode == "llm" else 0

    def _prompt_evidence(self, evidence: list[Evidence]) -> list[Evidence]:
        """Bound the evidence shown to the LLM (context window + cost control).

        The best 3 items of every retrieval round are always kept (so a retry
        round can actually change the outcome); remaining slots go to the
        highest-scoring items. Original E# order is preserved.
        """
        limit = self.settings.prompt_evidence_limit
        if len(evidence) <= limit:
            return evidence
        chosen: dict[str, Evidence] = {}
        rounds = sorted({e.round for e in evidence})
        per_round = max(1, min(3, limit // max(len(rounds), 1)))
        for r in rounds:
            for e in sorted((x for x in evidence if x.round == r), key=lambda x: -x.score)[:per_round]:
                chosen[e.id] = e
        for e in sorted(evidence, key=lambda x: -x.score):
            if len(chosen) >= limit:
                break
            chosen.setdefault(e.id, e)
        return [e for e in evidence if e.id in chosen]

    # ------------------------------------------------------------------ Adaptive routing nodes
    def route_query(self, state: ResearchState) -> dict:
        mode, reason, analysis = heuristics.classify_route(state["question"], state.get("documents", []))
        detail = f"route={mode} ({reason}); intent={analysis.intent}; calc={analysis.calculation_type}"
        return {
            "route_mode": mode,
            "route_reason": reason,
            "escalated": False,
            "analysis": analysis,
            "trace": _ev(
                "route_query",
                f"Routed to {mode} path",
                detail,
                route_mode=mode,
                route_reason=reason,
                analysis=analysis.model_dump(),
            ),
        }

    def route_after_triage(self, state: ResearchState) -> Literal["fast_plan", "analyze_question"]:
        return "fast_plan" if state.get("route_mode") == "fast" else "analyze_question"

    def fast_plan(self, state: ResearchState) -> dict:
        question, docs = state["question"], state.get("documents", [])
        analysis: QuestionAnalysis = state.get("analysis") or heuristics.heuristic_analysis(question, docs)
        tasks = heuristics.heuristic_plan(question, analysis, docs, MAX_PLAN_TASKS)
        clean: list[SearchTask] = []
        seen: set[str] = set()
        for t in tasks:
            q = (t.query or "").strip()[:300]
            if not q or q.lower() in seen:
                continue
            seen.add(q.lower())
            clean.append(SearchTask(query=q, rationale=t.rationale))
        if not clean:
            clean = [SearchTask(query=question, rationale="original question")]
        detail = " | ".join(t.query for t in clean)
        return {
            "analysis": analysis,
            "plan": clean,
            "pending_tasks": clean,
            "retrieval_round": 0,
            "retry_count": 0,
            "llm_calls": 0,
            "trace": _ev(
                "fast_plan",
                f"Fast plan: {len(clean)} deterministic search task(s)",
                detail,
                tasks=[t.model_dump() for t in clean],
            ),
        }

    def _fast_gate_passes(self, state: ResearchState) -> bool:
        """Deterministic safety gate for bypassing reflection on single-doc factual lookups."""
        analysis: QuestionAnalysis = state["analysis"]
        evidence: list[Evidence] = state.get("evidence", [])
        if not evidence or analysis.intent != "metric_lookup" or not analysis.metrics:
            return False
        texts = [e.text for e in evidence]
        missing_metrics, missing_years = heuristics.coverage(analysis, texts)
        if missing_years or missing_metrics:
            return False
        if heuristics.detect_future_realised_years(state["question"], analysis.years, state.get("documents", [])):
            return False
        if heuristics.missing_quarters(state["question"], texts):
            return False
        return True

    # ------------------------------------------------------------------ Node A
    def analyze_question(self, state: ResearchState) -> dict:
        question, docs = state["question"], state.get("documents", [])
        warnings: list[str] = []
        calls = 0
        try:
            if not self._budget_left(state):
                raise RuntimeError("LLM call budget exhausted")
            calls = self._uses_llm()
            analysis = self.model.analyze(question, docs)
        except Exception as exc:
            log.warning("analyze_question fell back to heuristics: %s", exc)
            warnings.append(f"Question analysis fell back to rules ({type(exc).__name__}).")
            analysis = heuristics.heuristic_analysis(question, docs)

        # Deterministic post-validation: years literally in the question are authoritative.
        q_years = heuristics.extract_years(question)
        years = sorted(set(analysis.years) | set(q_years))
        if analysis.calculation_type != "none":
            analysis.needs_calculation = True
        if analysis.needs_calculation and analysis.calculation_type == "none":
            analysis.calculation_type = "yoy_growth" if len(years) >= 2 else "percent_change"
        if analysis.calculation_type == "yoy_growth" and len(years) == 1:
            years = [years[0] - 1, years[0]]
        if analysis.intent == "comparison" and analysis.needs_calculation and not heuristics.is_explicit_calculation(question):
            analysis.needs_calculation = False
            analysis.calculation_type = "none"
        analysis.years = years
        if not analysis.metrics:
            analysis.metrics = heuristics.detect_metrics(question)

        detail = (
            f"intent={analysis.intent}; metrics={', '.join(analysis.metrics) or '-'}; "
            f"years={', '.join(map(str, analysis.years)) or '-'}; calculation={analysis.calculation_type}"
        )
        return {
            "analysis": analysis,
            "llm_calls": calls,
            "retrieval_round": 0,
            "retry_count": 0,
            "warnings": warnings,
            "trace": _ev("analyze_question", "Analyzed question", detail, analysis=analysis.model_dump()),
        }

    # ------------------------------------------------------------------ Node B
    def plan_research(self, state: ResearchState) -> dict:
        question, docs = state["question"], state.get("documents", [])
        analysis: QuestionAnalysis = state["analysis"]
        warnings: list[str] = []
        calls = 0
        try:
            if not self._budget_left(state):
                raise RuntimeError("LLM call budget exhausted")
            calls = self._uses_llm()
            tasks = self.model.plan(question, analysis, docs, MAX_PLAN_TASKS).tasks
        except Exception as exc:
            log.warning("plan_research fell back to heuristics: %s", exc)
            warnings.append(f"Research planning fell back to rules ({type(exc).__name__}).")
            tasks = heuristics.heuristic_plan(question, analysis, docs, MAX_PLAN_TASKS)

        valid_ids = set(state.get("document_ids", []))
        clean: list[SearchTask] = []
        seen: set[str] = set()
        for t in tasks:
            q = (t.query or "").strip()[:300]
            if not q or q.lower() in seen:
                continue
            seen.add(q.lower())
            clean.append(SearchTask(query=q, rationale=t.rationale,
                                    document_id=t.document_id if t.document_id in valid_ids else None))
        if not clean:
            clean = [SearchTask(query=question, rationale="original question")]
        # Comparisons: guarantee every selected document is searched on its own.
        if analysis.intent == "comparison" and len(docs) > 1:
            covered = {t.document_id for t in clean if t.document_id}
            topic = " ".join(analysis.metrics) or question
            for d in docs:
                if d["id"] not in covered:
                    clean.append(SearchTask(query=f"{d.get('company') or ''} {topic}".strip(),
                                            rationale=f"cover {d.get('original_name')}", document_id=d["id"]))
        clean = clean[: MAX_PLAN_TASKS + len(docs)]
        detail = " | ".join(t.query for t in clean)
        return {
            "plan": clean,
            "pending_tasks": clean,
            "llm_calls": calls,
            "warnings": warnings,
            "trace": _ev("plan_research", f"Planned {len(clean)} search task(s)", detail,
                         tasks=[t.model_dump() for t in clean]),
        }

    # ------------------------------------------------------------------ Node C
    def retrieve_evidence(self, state: ResearchState) -> dict:
        tasks: list[SearchTask] = state.get("pending_tasks", [])
        existing: list[Evidence] = state.get("evidence", [])
        docs = {d["id"]: d for d in state.get("documents", [])}
        round_no = state.get("retrieval_round", 0) + 1
        seen = {e.chunk_id for e in existing}
        capacity = max(self.settings.max_evidence_items - len(existing), 0)
        candidates: list[tuple[float, Evidence]] = []
        next_id = len(existing) + 1
        per_query: list[dict] = []
        for task in tasks:
            scope = [task.document_id] if task.document_id else state.get("document_ids", [])
            hits = self.retriever.search(task.query, scope, self.settings.retrieval_top_k)
            per_query.append({"query": task.query, "hits": len(hits),
                              "pages": sorted({h.page for h in hits})[:8]})
            for h in hits:
                if h.chunk_id in seen:
                    continue
                seen.add(h.chunk_id)
                d = docs.get(h.document_id, {})
                candidates.append((h.score, Evidence(
                    id="", chunk_id=h.chunk_id, document_id=h.document_id,
                    document_name=d.get("original_name", h.document_id), company=d.get("company"),
                    fiscal_year=d.get("fiscal_year"), page=h.page, text=h.text, score=h.score,
                    query=task.query, round=round_no,
                )))
        # keep the best new candidates within the evidence budget, preserving rank order
        candidates.sort(key=lambda x: -x[0])
        new: list[Evidence] = []
        for _, ev in candidates[:capacity]:
            ev.id = f"E{next_id}"
            next_id += 1
            new.append(ev)
        detail = f"round {round_no}: {len(new)} new passage(s) from {len(tasks)} quer{'y' if len(tasks) == 1 else 'ies'}"
        return {
            "evidence": new,
            "queries_issued": [t.query for t in tasks],
            "retrieval_round": round_no,
            "pending_tasks": [],
            "trace": _ev("retrieve_evidence", "Retrieved evidence", detail, round=round_no, queries=per_query,
                         evidence=[{"id": e.id, "document": e.document_name, "page": e.page} for e in new]),
        }

    def route_after_retrieval(self, state: ResearchState) -> Literal["calculate", "final_answer", "reflect"]:
        analysis: QuestionAnalysis = state["analysis"]
        if analysis.needs_calculation:
            return "calculate"
        if (
            self.settings.agent_adaptive_routing
            and state.get("route_mode") == "fast"
            and not state.get("escalated")
            and state.get("retrieval_round", 0) == 1
            and self._fast_gate_passes(state)
        ):
            return "final_answer"
        return "reflect"

    def route_after_calculate(self, state: ResearchState) -> Literal["final_answer", "reflect"]:
        """Fast-path grounded-calculation gate: skip reflection only if all calcs are grounded and complete."""
        if not (
            self.settings.agent_adaptive_routing
            and state.get("route_mode") == "fast"
            and not state.get("escalated")
            and state.get("retrieval_round", 0) == 1
        ):
            return "reflect"
        calcs: list[CalculationResult] = state.get("calculations", [])
        evidence: list[Evidence] = state.get("evidence", [])
        analysis: QuestionAnalysis = state["analysis"]
        has_grounded = any(c.ok and c.grounded for c in calcs)
        has_rejected = any((not c.ok) or (not c.grounded) for c in calcs)
        if not has_grounded or has_rejected or not evidence:
            return "reflect"
        texts = [e.text for e in evidence]
        _, missing_years = heuristics.coverage(analysis, texts)
        if missing_years:
            return "reflect"
        if heuristics.detect_future_realised_years(state["question"], analysis.years, state.get("documents", [])):
            return "reflect"
        if heuristics.missing_quarters(state["question"], texts):
            return "reflect"
        return "final_answer"

    # ------------------------------------------------------------------ Node D
    def calculate(self, state: ResearchState) -> dict:
        analysis: QuestionAnalysis = state["analysis"]
        evidence: list[Evidence] = state.get("evidence", [])
        if not evidence:
            return {"calculations": [], "trace": _ev("calculate", "Calculation skipped", "no evidence available")}
        warnings: list[str] = []
        calls = 0
        note = ""
        try:
            if not self._budget_left(state):
                raise RuntimeError("LLM call budget exhausted")
            calls = self._uses_llm()
            tool_calls, note = self.model.request_calculations(
                state["question"], analysis, self._prompt_evidence(evidence), MAX_TOOL_CALLS
            )
        except Exception as exc:
            log.warning("calculation tool-calling failed: %s", exc)
            warnings.append(f"Calculation step failed ({type(exc).__name__}: {exc}).")
            tool_calls = []

        by_id = {e.id: e for e in evidence}
        results: list[CalculationResult] = []
        for call in tool_calls[:MAX_TOOL_CALLS]:
            res = execute_tool_call(call["name"], call.get("args", {}))
            self._ground(res, by_id)
            results.append(res)

        if results:
            detail = "; ".join(
                f"{r.tool}({r.metric}) = {r.display}" + ("" if r.grounded else " [ungrounded]") if r.ok
                else f"{r.tool}({r.metric}) failed: {r.error}" for r in results
            )
        else:
            detail = note or "model did not request a calculation"
        return {
            "calculations": results,
            "llm_calls": calls,
            "warnings": warnings,
            "trace": _ev("calculate", f"Executed {len(results)} calculator tool call(s)", detail,
                         tool_calls=tool_calls, results=[r.model_dump() for r in results]),
        }

    @staticmethod
    def _ground(res: CalculationResult, by_id: dict[str, Evidence]) -> None:
        """Verify every tool input literally appears in the evidence it cites."""
        cited = [by_id[i] for i in res.evidence_ids if i in by_id]
        unknown = [i for i in res.evidence_ids if i not in by_id]
        notes: list[str] = []
        if unknown:
            notes.append(f"unknown evidence ids cited: {', '.join(unknown)}")
        if not cited:
            notes.append("no valid evidence cited for inputs")
            res.grounded = False
            res.grounding_notes = notes
            return
        text = "\n".join(e.text for e in cited)
        ok = True
        for inp in res.inputs:
            if inp.value is None or not value_in_text(inp.value, text):
                ok = False
                notes.append(f"value {inp.value} ({inp.period}) not found in cited evidence")
        # unit grounding: the currency the model claims must be consistent with
        # the currency markers printed in the cited passage(s)
        printed = currencies_in_text(text)
        for inp in res.inputs:
            unit = parse_unit(inp.unit)
            if unit.kind == "currency" and printed and unit.currency not in printed:
                ok = False
                notes.append(
                    f"unit {inp.unit!r} conflicts with currency printed in cited evidence ({', '.join(sorted(printed))})"
                )
                break
        # cross-check against a change the report itself prints next to the figure
        if res.ok and res.value is not None and res.tool in {"yoy_growth", "percent_change"}:
            new_inp = res.inputs[0] if res.tool == "yoy_growth" else res.inputs[-1]
            if new_inp.value is not None:
                conflict = change_conflict(new_inp.value, res.value, text)
                if conflict:
                    ok = False
                    notes.append(conflict)
        res.grounded = ok
        res.grounding_notes = notes

    # ------------------------------------------------------------------ Node E
    def reflect(self, state: ResearchState) -> dict:
        analysis: QuestionAnalysis = state["analysis"]
        evidence: list[Evidence] = state.get("evidence", [])
        calcs: list[CalculationResult] = state.get("calculations", [])
        issued: list[str] = state.get("queries_issued", [])
        warnings: list[str] = []

        # deterministic checks (cannot be overridden by the model)
        hard_gaps: list[str] = []
        if not evidence:
            hard_gaps.append("no relevant passages were retrieved")
        if analysis.needs_calculation and not any(c.ok and c.grounded for c in calcs):
            hard_gaps.append("required calculation has no successful, evidence-grounded result")
        _, missing_years = heuristics.coverage(analysis, [e.text for e in evidence])
        if missing_years:
            hard_gaps.append(f"no evidence mentions year(s) {', '.join(map(str, missing_years))}")
        future_realised = heuristics.detect_future_realised_years(state["question"], analysis.years, state.get("documents", []))
        if future_realised:
            doc_years = [int(d["fiscal_year"]) for d in state.get("documents", []) if d.get("fiscal_year")]
            max_fy = max(doc_years)
            hard_gaps.append(
                f"selected report(s) only cover up to FY{max_fy} and cannot confirm actual/realised results "
                f"for future year(s) {', '.join(map(str, future_realised))}"
            )
        miss_q = heuristics.missing_quarters(state["question"], [e.text for e in evidence])
        if miss_q:
            hard_gaps.append(f"no evidence mentions requested quarter(s) {', '.join(miss_q)}")

        calls = 0
        if evidence and self._budget_left(state):
            try:
                calls = self._uses_llm()
                result = self.model.reflect(state["question"], analysis, self._prompt_evidence(evidence), calcs, issued)
            except Exception as exc:
                log.warning("reflection fell back to rules: %s", exc)
                warnings.append(f"Reflection fell back to rules ({type(exc).__name__}).")
                result = ReflectionResult(is_sufficient=not hard_gaps)
        else:
            result = ReflectionResult(is_sufficient=False if not evidence else not hard_gaps)

        if hard_gaps:
            result.is_sufficient = False
            result.knowledge_gap = "; ".join(filter(None, [result.knowledge_gap, *hard_gaps]))
        if not result.is_sufficient and not result.follow_up_queries and not future_realised:
            result.follow_up_queries = heuristics.fallback_followups(analysis, issued)
        result.follow_up_queries = result.follow_up_queries[:3]

        escalated = bool(
            self.settings.agent_adaptive_routing
            and state.get("route_mode") == "fast"
            and not state.get("escalated")
        )
        verdict = "sufficient" if result.is_sufficient else "insufficient"
        detail = verdict + (f" - gap: {result.knowledge_gap}" if result.knowledge_gap else "")
        if escalated:
            detail += " [escalated from fast path]"
        out: dict[str, Any] = {
            "reflection": result,
            "llm_calls": calls,
            "warnings": warnings,
            "trace": _ev(
                "reflect",
                f"Evidence {verdict}",
                detail,
                reflection=result.model_dump(),
                hard_gaps=hard_gaps,
                retry_count=state.get("retry_count", 0),
                escalated=escalated or bool(state.get("escalated")),
            ),
        }
        if escalated:
            out["escalated"] = True
        return out

    def route_after_reflection(self, state: ResearchState) -> Literal["refine_queries", "final_answer"]:
        reflection: ReflectionResult = state["reflection"]
        if reflection.is_sufficient:
            return "final_answer"
        if state.get("retry_count", 0) >= self.settings.agent_max_retry_rounds:
            return "final_answer"
        return "refine_queries"

    # ------------------------------------------------------------------ Node F
    def refine_queries(self, state: ResearchState) -> dict:
        reflection: ReflectionResult = state["reflection"]
        analysis: QuestionAnalysis = state["analysis"]
        issued_low = {q.lower().strip() for q in state.get("queries_issued", [])}
        queries = [q.strip()[:300] for q in reflection.follow_up_queries if q and q.lower().strip() not in issued_low]
        future_realised = heuristics.detect_future_realised_years(state["question"], analysis.years, state.get("documents", []))
        if not queries and not future_realised:
            queries = heuristics.fallback_followups(analysis, list(issued_low))
        queries = list(dict.fromkeys(queries))[:3]
        tasks = [SearchTask(query=q, rationale=f"retry: {reflection.knowledge_gap[:120]}") for q in queries]
        retry = state.get("retry_count", 0) + 1
        detail = f"retry {retry}/{self.settings.agent_max_retry_rounds}: " + (" | ".join(queries) or "no new queries")
        return {
            "pending_tasks": tasks,
            "retry_count": retry,
            "trace": _ev("refine_queries", "Refined search queries", detail, queries=queries, retry=retry),
        }

    def route_after_refine(self, state: ResearchState) -> Literal["retrieve_evidence", "final_answer"]:
        return "retrieve_evidence" if state.get("pending_tasks") else "final_answer"

    # ------------------------------------------------------------------ Node G
    def final_answer(self, state: ResearchState) -> dict:
        question = state["question"]
        analysis: QuestionAnalysis = state["analysis"]
        evidence: list[Evidence] = state.get("evidence", [])
        calcs: list[CalculationResult] = state.get("calculations", [])
        reflection: ReflectionResult | None = state.get("reflection")
        warnings: list[str] = list(state.get("warnings", []))
        limitations: list[str] = []
        calls = 0

        if not evidence:
            final = FinalAnswer(
                status="insufficient_evidence",
                direct_answer="I could not find information in the selected documents that answers this question.",
                answer_markdown=(
                    "**I could not confirm an answer from the selected documents.** No relevant passages were "
                    "retrieved, so no figures or conclusions are reported."
                ),
                limitations=["No relevant evidence retrieved."], warnings=warnings,
                mode=self.model.mode, model=self.model.model_name,
            )
            return {"final": final, "trace": _ev("final_answer", "Answer: insufficient evidence")}

        try:
            if not self._budget_left(state):
                raise RuntimeError("LLM call budget exhausted")
            calls = self._uses_llm()
            draft = self.model.answer(question, analysis, self._prompt_evidence(evidence), calcs, reflection)
        except Exception as exc:
            log.warning("answer generation failed: %s", exc)
            warnings.append(f"Answer generation failed ({type(exc).__name__}); showing extractive fallback.")
            from app.agent.models import ExtractiveResearchModel

            draft = ExtractiveResearchModel().answer(question, analysis, evidence, calcs, reflection)

        fast_gate_ok = bool(
            self.settings.agent_adaptive_routing
            and state.get("route_mode") == "fast"
            and not state.get("escalated")
            and reflection is None
        )
        final = self._compose(draft, question, evidence, calcs, reflection, warnings, limitations, fast_gate_ok=fast_gate_ok)
        detail = f"status={final.status}; {len(final.citations)} citation(s)"
        return {"final": final, "llm_calls": calls,
                "trace": _ev("final_answer", "Composed final answer", detail, status=final.status)}

    def _compose(self, draft: DraftAnswer, question: str, evidence: list[Evidence], calcs: list[CalculationResult],
                 reflection: ReflectionResult | None, warnings: list[str], limitations: list[str],
                 fast_gate_ok: bool = False) -> FinalAnswer:
        direct, ids1, bad1 = validate_citations(draft.direct_answer.strip(), evidence)
        analysis, ids2, bad2 = validate_citations(draft.analysis.strip(), evidence)
        cited = list(dict.fromkeys(ids1 + ids2))
        if bad1 or bad2:
            warnings.append(f"Removed citations to non-existent evidence: {', '.join(sorted(set(bad1 + bad2)))}")
        ok_calcs = [c for c in calcs if c.ok and c.grounded]
        all_text = "\n".join([direct, analysis] + [f"[{e}]" for c in ok_calcs for e in c.evidence_ids])
        _, all_ids, _ = validate_citations(all_text, evidence)

        status = draft.status
        verified_sufficient = (reflection is not None and reflection.is_sufficient) or fast_gate_ok
        if (
            status == "insufficient_evidence"
            and verified_sufficient
            and all_ids
            and direct
            and not heuristics.has_refusal_phrase(direct)
            and not any(c.ok and not c.grounded for c in calcs)
        ):
            status = "answered"

        if status == "answered" and not cited and not ok_calcs:
            status = "partial"
            warnings.append("The answer contained no valid citations; treat it as unverified.")
        if reflection and not reflection.is_sufficient:
            gap = reflection.knowledge_gap or "insufficient evidence"
            limitations.append(f"Evidence review flagged gaps: {gap}")
            if "cannot confirm actual/realised results for future year(s)" in gap or "no evidence mentions requested quarter(s)" in gap:
                status = "insufficient_evidence"
            elif status == "answered":
                status = "partial"
        if draft.uncertainty:
            limitations.append(draft.uncertainty.strip())
        if self.model.mode == "llm":
            unver = unverified_numbers(f"{direct}\n{analysis}", evidence, [c for c in calcs if c.grounded], question)
            if unver:
                warnings.append(
                    "Figures not found verbatim in evidence or calculator output (verify manually): " + ", ".join(unver)
                )
        for c in calcs:
            if c.ok and not c.grounded:
                warnings.append(
                    f"Calculation '{c.metric}' was rejected by verification: " + "; ".join(c.grounding_notes)
                )

        md = [f"**Answer.** {direct}"]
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
        citations = build_citations(f"{direct}\n{analysis}", all_ids, evidence)
        return FinalAnswer(
            status=status, answer_markdown="\n".join(md), direct_answer=direct, analysis=analysis,
            citations=citations, calculations=calcs, limitations=limitations,
            warnings=list(dict.fromkeys(warnings)), mode=self.model.mode, model=self.model.model_name,
        )

    # ------------------------------------------------------------------ running
    def initial_state(self, question: str, documents: list[dict]) -> ResearchState:
        return {
            "question": question,
            "document_ids": [d["id"] for d in documents],
            "documents": documents,
            "evidence": [],
            "queries_issued": [],
            "llm_calls": 0,
            "trace": [],
            "warnings": [],
        }

    def run(self, question: str, documents: list[dict]) -> ResearchState:
        return self.graph.invoke(self.initial_state(question, documents), {"recursion_limit": 40})

    async def astream_updates(self, question: str, documents: list[dict]) -> AsyncIterator[tuple[str, dict]]:
        """Yield ``(node_name, state_update)`` pairs as each node finishes."""
        start = time.monotonic()
        async with asyncio.timeout(self.settings.agent_timeout_s):
            async for chunk in self.graph.astream(
                self.initial_state(question, documents), {"recursion_limit": 40}, stream_mode="updates"
            ):
                for node, update in chunk.items():
                    yield node, (update or {})
        log.info("agent run finished in %.1fs", time.monotonic() - start)
