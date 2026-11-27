"""LangGraph state definition.

Fields annotated with a reducer are *accumulated* across node updates (and
across retry rounds); all other fields are overwritten by the latest update.
Pattern adapted from google-gemini/gemini-fullstack-langgraph-quickstart
(Apache-2.0), see THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from app.agent.schemas import (
    Evidence,
    FinalAnswer,
    QuestionAnalysis,
    ReflectionResult,
    SearchTask,
    TraceEvent,
)
from app.tools.financial import CalculationResult


def merge_evidence(existing: list[Evidence], new: list[Evidence]) -> list[Evidence]:
    """Append evidence, de-duplicating by chunk id (first occurrence wins)."""
    seen = {e.chunk_id for e in existing}
    out = list(existing)
    for e in new:
        if e.chunk_id not in seen:
            out.append(e)
            seen.add(e.chunk_id)
    return out


class ResearchState(TypedDict, total=False):
    # ---- inputs -------------------------------------------------------------
    question: str
    document_ids: list[str]
    documents: list[dict[str, Any]]  # catalog: id, name, company, fiscal_year

    # ---- Adaptive routing (optional) ----------------------------------------
    route_mode: Literal["fast", "deep"]
    route_reason: str
    escalated: bool

    # ---- Node A / B -----------------------------------------------------------
    analysis: QuestionAnalysis
    plan: list[SearchTask]
    pending_tasks: list[SearchTask]  # tasks for the next retrieval pass

    # ---- Node C (accumulated) ---------------------------------------------------
    evidence: Annotated[list[Evidence], merge_evidence]
    queries_issued: Annotated[list[str], operator.add]
    retrieval_round: int  # number of completed retrieval passes

    # ---- Node D ----------------------------------------------------------------
    calculations: list[CalculationResult]

    # ---- Node E / F --------------------------------------------------------------
    reflection: ReflectionResult
    retry_count: int  # extra retrieval rounds triggered by reflection

    # ---- Node G ----------------------------------------------------------------
    final: FinalAnswer

    # ---- bookkeeping (accumulated) -------------------------------------------------
    llm_calls: Annotated[int, operator.add]
    trace: Annotated[list[TraceEvent], operator.add]
    warnings: Annotated[list[str], operator.add]
