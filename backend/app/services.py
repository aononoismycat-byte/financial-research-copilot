"""Process-wide singletons (database, retriever, agent) with lazy construction."""

from __future__ import annotations

import threading
from functools import lru_cache

from app.agent.graph import ResearchAgent
from app.agent.models import build_research_model
from app.config import Settings, get_settings
from app.retrieval.retriever import HybridRetriever
from app.storage.db import Database

_agent_lock = threading.Lock()
_agent: ResearchAgent | None = None


@lru_cache
def get_db() -> Database:
    return Database(get_settings().db_path)


def get_agent(settings: Settings | None = None) -> ResearchAgent:
    global _agent
    with _agent_lock:
        if _agent is None:
            settings = settings or get_settings()
            _agent = ResearchAgent(build_research_model(settings), HybridRetriever(get_db(), settings), settings)
        return _agent


def set_agent(agent: ResearchAgent | None) -> None:
    """Testing hook: inject a pre-built agent (e.g. with a scripted fake model)."""
    global _agent
    with _agent_lock:
        _agent = agent
