"""Agent endpoints: blocking JSON and Server-Sent Events streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.api.schemas import AskRequest, AskResponse
from app.config import get_settings
from app.services import get_agent, get_db

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/agent", tags=["agent"])


def _resolve_documents(ids: list[str]) -> list[dict]:
    db = get_db()
    docs = []
    for doc_id in dict.fromkeys(ids):
        doc = db.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"Document {doc_id!r} not found")
        if doc["status"] != "ready":
            raise HTTPException(status_code=409, detail=f"Document {doc['original_name']!r} is not ready ({doc['status']})")
        docs.append({k: doc[k] for k in ("id", "original_name", "company", "fiscal_year", "page_count")})
    return docs


def _agent_or_503():
    try:
        return get_agent()
    except RuntimeError as exc:  # e.g. provider misconfigured
        raise HTTPException(status_code=503, detail=f"Agent unavailable: {exc}") from exc


@router.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest) -> AskResponse:
    docs = _resolve_documents(body.document_ids)
    agent = _agent_or_503()
    start = time.monotonic()
    try:
        state = await asyncio.wait_for(
            asyncio.to_thread(agent.run, body.question.strip(), docs), timeout=get_settings().agent_timeout_s
        )
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Agent run timed out") from exc
    except Exception as exc:
        log.exception("agent run failed")
        raise HTTPException(status_code=500, detail=f"Agent run failed: {type(exc).__name__}") from exc
    return AskResponse(
        answer=state["final"], trace=state.get("trace", []), llm_calls=state.get("llm_calls", 0),
        retrieval_rounds=state.get("retrieval_round", 0), duration_s=round(time.monotonic() - start, 2),
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.post("/stream")
async def stream(body: AskRequest) -> StreamingResponse:
    docs = _resolve_documents(body.document_ids)
    agent = _agent_or_503()
    run_id = uuid.uuid4().hex[:10]

    async def gen() -> AsyncIterator[str]:
        start = time.monotonic()
        llm_calls = 0
        rounds = 0
        trace: list[dict] = []
        yield _sse("start", {"run_id": run_id, "mode": agent.model.mode, "model": agent.model.model_name})
        try:
            async for node, update in agent.astream_updates(body.question.strip(), docs):
                llm_calls += update.get("llm_calls", 0) or 0
                rounds = update.get("retrieval_round", rounds)
                events = [e.model_dump() for e in update.get("trace", [])]
                trace.extend(events)
                yield _sse("node", {"node": node, "events": events})
                if node == "final_answer" and update.get("final") is not None:
                    yield _sse("final", {
                        "answer": update["final"].model_dump(),
                        "trace": trace,
                        "llm_calls": llm_calls,
                        "retrieval_rounds": rounds,
                        "duration_s": round(time.monotonic() - start, 2),
                    })
        except TimeoutError:
            yield _sse("error", {"message": "Agent run timed out"})
        except Exception as exc:
            log.exception("stream run %s failed", run_id)
            yield _sse("error", {"message": f"Agent run failed: {type(exc).__name__}: {exc}"})
        yield _sse("done", {"run_id": run_id})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
