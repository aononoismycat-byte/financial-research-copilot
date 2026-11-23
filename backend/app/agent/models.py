"""Reasoning back-ends used by the agent nodes.

``LLMResearchModel``        —any LangChain chat model with tool calling
                              (production: ``ChatOpenAI`` against an
                              OpenAI-compatible endpoint; tests: a scripted
                              fake chat model).
``ExtractiveResearchModel`` —NO LLM. Rule-based analysis/planning/reflection
                              and verbatim extractive answers. It never
                              extracts numbers or performs calculations, and
                              the UI labels its answers as extractive.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from app.agent import heuristics, prompts
from app.agent.schemas import (
    DraftAnswer,
    Evidence,
    QuestionAnalysis,
    ReflectionResult,
    ResearchPlan,
    SearchTask,
)
from app.config import Settings
from app.tools.calculator_tools import CALCULATOR_TOOLS
from app.tools.financial import CalculationResult

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMOutputError(RuntimeError):
    pass


class ResearchModel(Protocol):
    mode: str
    model_name: str

    def analyze(self, question: str, documents: list[dict]) -> QuestionAnalysis: ...
    def plan(self, question: str, analysis: QuestionAnalysis, documents: list[dict], max_tasks: int) -> ResearchPlan: ...
    def request_calculations(self, question: str, analysis: QuestionAnalysis, evidence: list[Evidence],
                             max_calls: int) -> tuple[list[dict[str, Any]], str]: ...
    def reflect(self, question: str, analysis: QuestionAnalysis, evidence: list[Evidence],
                calculations: list[CalculationResult], queries_issued: list[str]) -> ReflectionResult: ...
    def answer(self, question: str, analysis: QuestionAnalysis, evidence: list[Evidence],
               calculations: list[CalculationResult], reflection: ReflectionResult | None) -> DraftAnswer: ...


_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_JSON_RE = re.compile(r"\{.*\}", re.S)


def _strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


class LLMResearchModel:
    mode = "llm"

    def __init__(self, chat: BaseChatModel, model_name: str = "", evidence_chars: int = 1200):
        self.chat = chat
        self.model_name = model_name or getattr(chat, "model_name", "") or type(chat).__name__
        self.evidence_chars = evidence_chars

    # -- helpers -----------------------------------------------------------------
    @staticmethod
    def _messages(system: str, user: str) -> list[BaseMessage]:
        return [SystemMessage(content=system), HumanMessage(content=user)]

    def _structured(self, schema: type[T], system: str, user: str) -> T:
        messages = self._messages(system, user)
        try:
            # function calling is the most widely supported structured-output
            # mechanism across OpenAI-compatible servers
            runnable = self.chat.with_structured_output(schema, method="function_calling", include_raw=True)
        except (TypeError, ValueError):  # chat models without a `method` option
            runnable = self.chat.with_structured_output(schema, include_raw=True)
        out = runnable.invoke(messages)
        parsed = out.get("parsed") if isinstance(out, dict) else out
        if isinstance(parsed, schema):
            return parsed
        if isinstance(parsed, dict):
            return schema.model_validate(parsed)
        raw: AIMessage | None = out.get("raw") if isinstance(out, dict) else None
        # Some OpenAI-compatible servers ignore forced tool_choice and reply in text/JSON.
        if raw is not None:
            for call in getattr(raw, "tool_calls", []) or []:
                try:
                    return schema.model_validate(call.get("args", {}))
                except ValidationError:
                    pass
            m = _JSON_RE.search(_strip_think(str(raw.content)))
            if m:
                try:
                    return schema.model_validate(json.loads(m.group(0)))
                except (ValidationError, json.JSONDecodeError):
                    pass
        err = out.get("parsing_error") if isinstance(out, dict) else None
        raise LLMOutputError(f"model did not return a valid {schema.__name__}: {err}")

    # -- nodes ----------------------------------------------------------------------
    def analyze(self, question: str, documents: list[dict]) -> QuestionAnalysis:
        system = prompts.ANALYZE_SYSTEM.format(catalog=prompts.format_catalog(documents))
        return self._structured(QuestionAnalysis, system, f"Question: {question}")

    def plan(self, question: str, analysis: QuestionAnalysis, documents: list[dict], max_tasks: int) -> ResearchPlan:
        system = prompts.PLAN_SYSTEM.format(
            catalog=prompts.format_catalog(documents), analysis=analysis.model_dump_json(), max_tasks=max_tasks
        )
        return self._structured(ResearchPlan, system, f"Question: {question}")

    def request_calculations(self, question, analysis, evidence, max_calls):
        system = prompts.CALC_SYSTEM.format(untrusted=prompts.UNTRUSTED_NOTICE, max_calls=max_calls)
        user = (
            f"Question: {question}\nRequired calculation type: {analysis.calculation_type}\n"
            f"Metrics: {', '.join(analysis.metrics)}\nYears: {', '.join(map(str, analysis.years))}\n\n"
            f"{prompts.format_evidence(evidence, self.evidence_chars)}"
        )
        msg = self.chat.bind_tools(CALCULATOR_TOOLS).invoke(self._messages(system, user))
        calls = [{"name": c["name"], "args": c.get("args", {})} for c in (msg.tool_calls or [])]
        return calls[:max_calls], _strip_think(str(msg.content))[:500]

    def reflect(self, question, analysis, evidence, calculations, queries_issued):
        system = prompts.REFLECT_SYSTEM.format(untrusted=prompts.UNTRUSTED_NOTICE)
        user = (
            f"Question: {question}\nAnalysis: {analysis.model_dump_json()}\n"
            f"Queries already issued: {json.dumps(queries_issued)}\n\n"
            f"Calculation results:\n{prompts.format_calculations(calculations)}\n\n"
            f"{prompts.format_evidence(evidence, max_chars=900)}"
        )
        return self._structured(ReflectionResult, system, user)

    def answer(self, question, analysis, evidence, calculations, reflection):
        system = prompts.ANSWER_SYSTEM.format(untrusted=prompts.UNTRUSTED_NOTICE)
        refl = reflection.model_dump_json() if reflection else "{}"
        user = (
            f"Question: {question}\n\nCalculation results (authoritative, from Python tools):\n"
            f"{prompts.format_calculations(calculations)}\n\nReviewer notes: {refl}\n\n"
            f"{prompts.format_evidence(evidence, self.evidence_chars)}"
        )
        return self._structured(DraftAnswer, system, user)


class ExtractiveResearchModel:
    """Deterministic no-LLM mode (clearly labelled as such in API and UI)."""

    mode = "extractive"
    model_name = "extractive (no LLM)"

    def analyze(self, question, documents):
        return heuristics.heuristic_analysis(question, documents)

    def plan(self, question, analysis, documents, max_tasks):
        return ResearchPlan(tasks=heuristics.heuristic_plan(question, analysis, documents, max_tasks))

    def request_calculations(self, question, analysis, evidence, max_calls):
        return [], "Extractive mode has no language model to read figures from tables; no calculation performed."

    def reflect(self, question, analysis, evidence, calculations, queries_issued):
        if not evidence:
            return ReflectionResult(is_sufficient=False, knowledge_gap="No relevant passages retrieved.",
                                    follow_up_queries=heuristics.fallback_followups(analysis, queries_issued))
        missing_m, missing_y = heuristics.coverage(analysis, [e.text for e in evidence])
        ok = not missing_m and not missing_y
        gap = "; ".join(
            ([f"metrics not found: {', '.join(missing_m)}"] if missing_m else [])
            + ([f"years not found: {', '.join(map(str, missing_y))}"] if missing_y else [])
        )
        return ReflectionResult(
            is_sufficient=ok, found_relevant_data=bool(evidence), correct_company_and_period=not missing_y,
            knowledge_gap=gap, follow_up_queries=[] if ok else heuristics.fallback_followups(analysis, queries_issued),
        )

    def answer(self, question, analysis, evidence, calculations, reflection):
        from app.agent.citations import best_snippet

        top = sorted(evidence, key=lambda e: -e.score)[:3]
        bullets = "\n".join(
            f"- \"{best_snippet(e.text, question + ' ' + ' '.join(analysis.metrics), 260)}\" [{e.id}]" for e in top
        )
        return DraftAnswer(
            status="partial",
            direct_answer=(
                "Extractive mode (no LLM configured): below are the most relevant verbatim passages "
                "from the selected documents. No synthesis or calculation was performed."
            ),
            analysis=bullets,
            uncertainty="Configure an LLM provider (LLM_PROVIDER=openai) for synthesized answers and calculations.",
        )


def build_research_model(settings: Settings) -> ResearchModel:
    if settings.llm_provider == "extractive":
        return ExtractiveResearchModel()
    from langchain_openai import ChatOpenAI

    if not settings.llm_api_key and not settings.llm_base_url:
        raise RuntimeError("LLM_PROVIDER=openai requires LLM_API_KEY (or LLM_BASE_URL for a local server).")
    extra: dict[str, Any] = {}
    if settings.llm_reasoning_effort:
        extra["reasoning_effort"] = settings.llm_reasoning_effort
    chat = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key or "not-needed",
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        **extra,
    )
    return LLMResearchModel(chat, model_name=settings.llm_model, evidence_chars=settings.prompt_evidence_chars)


__all__ = [
    "ExtractiveResearchModel",
    "LLMOutputError",
    "LLMResearchModel",
    "ResearchModel",
    "SearchTask",
    "build_research_model",
]
