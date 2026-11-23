"""API tests, including end-to-end API -> LangGraph agent flows.

* ``test_e2e_extractive_*`` runs the REAL agent graph in no-LLM extractive mode.
* ``test_e2e_mock_llm_*`` runs the real graph with a scripted MOCK chat model.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from tests.conftest import ACME_PAGES, ScriptedChatModel, make_pdf, tool_msg
from tests.test_agent_graph import analysis, answer_citing, plan, reflect


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "apidata"))
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    from app import config, services

    config.get_settings.cache_clear()
    services.get_db.cache_clear()
    services.set_agent(None)
    from app.main import create_app

    with TestClient(create_app()) as c:
        yield c
    services.set_agent(None)
    config.get_settings.cache_clear()
    services.get_db.cache_clear()


def upload(client, data: bytes, name="acme-2025.pdf", ctype="application/pdf", **form):
    return client.post("/api/documents", files={"file": (name, data, ctype)}, data=form)


def ready_doc(client) -> str:
    r = upload(client, make_pdf(ACME_PAGES))
    assert r.status_code == 201, r.text
    doc_id = r.json()["document"]["id"]
    # TestClient runs BackgroundTasks synchronously before returning
    d = client.get(f"/api/documents/{doc_id}").json()
    assert d["status"] == "ready", d
    return doc_id


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        ev = data = None
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
        out.append((ev, data))
    return out


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["llm_provider"] == "extractive" and body["documents_ready"] == 0


def test_upload_list_get_file_delete(client):
    doc_id = ready_doc(client)
    docs = client.get("/api/documents").json()
    assert [d["id"] for d in docs] == [doc_id]
    assert docs[0]["page_count"] == len(ACME_PAGES) and docs[0]["company"] == "Acme Bank plc"
    f = client.get(f"/api/documents/{doc_id}/file")
    assert f.status_code == 200 and f.headers["content-type"] == "application/pdf"
    assert f.content.startswith(b"%PDF-")
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_duplicate_upload(client):
    data = make_pdf(ACME_PAGES)
    first = upload(client, data).json()
    r = upload(client, data, name="renamed.pdf")
    assert r.status_code == 201 and r.json()["duplicate"] is True
    assert r.json()["document"]["id"] == first["document"]["id"]


@pytest.mark.parametrize(
    "name,data,ctype,status",
    [
        ("notes.txt", b"hello", "text/plain", 415),
        ("fake.pdf", b"MZ\x90 not a pdf", "application/pdf", 415),
        ("empty.pdf", b"", "application/pdf", 400),
    ],
)
def test_upload_rejections(client, name, data, ctype, status):
    r = upload(client, data, name=name, ctype=ctype)
    assert r.status_code == status
    assert r.json()["detail"]


def test_corrupt_pdf_marked_failed(client):
    r = upload(client, b"%PDF-1.7\nnot really", name="corrupt.pdf")
    assert r.status_code == 201
    d = client.get(f"/api/documents/{r.json()['document']['id']}").json()
    assert d["status"] == "failed" and d["error"]


def test_patch_metadata_and_reindex(client):
    doc_id = ready_doc(client)
    r = client.patch(f"/api/documents/{doc_id}", json={"company": "Acme Group", "fiscal_year": 2025})
    assert r.json()["company"] == "Acme Group"
    assert client.patch(f"/api/documents/{doc_id}", json={"fiscal_year": 1800}).status_code == 422
    assert client.post(f"/api/documents/{doc_id}/reindex").status_code == 202
    assert client.get(f"/api/documents/{doc_id}").json()["status"] == "ready"


def test_search_endpoint(client):
    doc_id = ready_doc(client)
    hits = client.post("/api/search", json={"query": "liquidity coverage ratio", "document_ids": [doc_id]}).json()
    assert hits[0]["page"] == 4 and "138%" in hits[0]["text"]


def test_ask_validation_errors(client):
    assert client.post("/api/agent/ask", json={"question": "hi there", "document_ids": []}).status_code == 422
    assert client.post("/api/agent/ask", json={"question": "x", "document_ids": ["a"]}).status_code == 422
    r = client.post("/api/agent/ask", json={"question": "What was revenue?", "document_ids": ["nope"]})
    assert r.status_code == 404


def test_ask_rejects_not_ready_document(client):
    r = upload(client, b"%PDF-1.7\nnot really", name="corrupt.pdf")
    doc_id = r.json()["document"]["id"]
    r = client.post("/api/agent/ask", json={"question": "What was revenue?", "document_ids": [doc_id]})
    assert r.status_code == 409


def test_e2e_extractive_ask(client):
    doc_id = ready_doc(client)
    r = client.post("/api/agent/ask", json={"question": "What is the liquidity coverage ratio?",
                                            "document_ids": [doc_id]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"]["mode"] == "extractive" and body["llm_calls"] == 0
    assert body["answer"]["citations"]
    assert any(c["page"] == 4 for c in body["answer"]["citations"])
    assert [e["node"] for e in body["trace"]][:3] == ["analyze_question", "plan_research", "retrieve_evidence"]


def test_e2e_mock_llm_stream(client):
    """API -> SSE -> LangGraph agent with a scripted MOCK model and a tool call."""
    from app.agent.graph import ResearchAgent
    from app.agent.models import LLMResearchModel
    from app.config import get_settings
    from app.retrieval.retriever import HybridRetriever
    from app.services import get_db, set_agent
    from tests.test_agent_graph import eid_with

    doc_id = ready_doc(client)

    def calc(messages):
        eid = eid_with(messages, "12,500")
        return tool_msg("yoy_growth", {
            "metric": "Profit before tax", "current_value": 12500, "current_unit": "$m", "current_period": "FY2025",
            "prior_value": 11000, "prior_unit": "$m", "prior_period": "FY2024", "evidence_ids": [eid]})

    chat = ScriptedChatModel(script=[
        analysis(intent="calculation", years=[2024, 2025], needs_calculation=True, calculation_type="yoy_growth"),
        plan("profit before tax income statement"), calc, reflect(True),
        answer_citing("12,500", text="Profit before tax rose 13.64% to $12,500m"),
    ])
    settings = get_settings()
    set_agent(ResearchAgent(LLMResearchModel(chat, model_name="mock"), HybridRetriever(get_db(), settings), settings))

    r = client.post("/api/agent/stream", json={"question": "How did profit before tax change YoY?",
                                               "document_ids": [doc_id]})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    kinds = [e for e, _ in events]
    assert kinds[0] == "start" and kinds[-1] == "done" and "final" in kinds
    node_seq = [d["node"] for e, d in events if e == "node"]
    assert node_seq == ["analyze_question", "plan_research", "retrieve_evidence", "calculate", "reflect",
                        "final_answer"]
    final = next(d for e, d in events if e == "final")
    assert final["answer"]["status"] == "answered"
    assert final["answer"]["calculations"][0]["grounded"] is True
    assert final["llm_calls"] == 5
    assert final["answer"]["citations"][0]["page"] == 3


def test_stream_reports_agent_errors(client):
    from app.services import set_agent

    doc_id = ready_doc(client)

    class Boom:
        class model:
            mode = "llm"
            model_name = "boom"

        async def astream_updates(self, *a, **k):
            raise RuntimeError("kaboom")
            yield  # pragma: no cover

    set_agent(Boom())  # type: ignore[arg-type]
    r = client.post("/api/agent/stream", json={"question": "What was revenue?", "document_ids": [doc_id]})
    events = parse_sse(r.text)
    assert ("error" in [e for e, _ in events]) and events[-1][0] == "done"
    assert "kaboom" in next(d for e, d in events if e == "error")["message"]
