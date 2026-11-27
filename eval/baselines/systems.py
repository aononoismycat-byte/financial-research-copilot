"""Thin evaluation registry re-exporting configurations A, B, C and D from the backend."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "backend") not in sys.path:
    sys.path.insert(0, str(REPO / "backend"))

from app.agent.baselines import (  # noqa: E402, F401
    AdaptiveAgentSystem,
    EvalRunResult,
    FullAgentSystem,
    NaiveRAGSystem,
    RAGWithToolsSystem,
    SystemId,
    run_eval_system,
)

SYSTEM_LABELS: dict[SystemId, str] = {
    "naive_rag": "A: Naive RAG",
    "rag_tools": "B: RAG + Tools",
    "full_agent": "C: Full LangGraph Agent",
    "adaptive_agent": "D: Adaptive Agent",
}

ALL_SYSTEMS: list[SystemId] = ["naive_rag", "rag_tools", "full_agent"]
ALL_EVAL_SYSTEMS: list[SystemId] = [*ALL_SYSTEMS, "adaptive_agent"]
