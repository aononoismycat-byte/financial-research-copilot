"""Smoke run: ingest a sample PDF into a scratch DB and run the agent once.

Usage: python scripts/smoke_agent.py <pdf> "<question>"  (env vars configure provider)
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.graph import ResearchAgent  # noqa: E402
from app.agent.models import build_research_model  # noqa: E402
from app.config import Settings  # noqa: E402
from app.ingestion.pipeline import process_document, register_upload  # noqa: E402
from app.retrieval.retriever import HybridRetriever  # noqa: E402
from app.storage.db import Database  # noqa: E402


def main() -> None:
    pdfs = sys.argv[1].split(",")
    question = sys.argv[2]
    data_dir = Path(os.environ.get("SMOKE_DATA_DIR", "data_smoke"))
    settings = Settings(data_dir=data_dir)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    db = Database(settings.db_path)
    docs = []
    for pdf in pdfs:
        p = Path(pdf)
        doc, dup = register_upload(db, settings, p.name, "application/pdf", p.read_bytes())
        if not dup or db.get_document(doc["id"])["status"] != "ready":
            t = time.time()
            process_document(db, settings, doc["id"])
            print(f"indexed {p.name} in {time.time() - t:.1f}s")
        d = db.get_document(doc["id"])
        print("doc:", d["id"], d["status"], d["company"], d["fiscal_year"], d["chunk_count"], d["error"])
        docs.append({k: d[k] for k in ("id", "original_name", "company", "fiscal_year", "page_count")})

    agent = ResearchAgent(build_research_model(settings), HybridRetriever(db, settings), settings)
    t = time.time()
    state = agent.run(question, docs)
    print(f"\n=== run took {time.time() - t:.1f}s, llm_calls={state.get('llm_calls')}, rounds={state.get('retrieval_round')}")
    for ev in state["trace"]:
        print(f"[{ev.node}] {ev.title}: {ev.detail}")
    final = state["final"]
    print("\n=== STATUS:", final.status, "| mode:", final.mode, final.model)
    print(final.answer_markdown)
    print("\n=== CITATIONS")
    for c in final.citations:
        print(f"{c.evidence_id} {c.document_name} p.{c.page}: {c.snippet[:200]}")
    print("\n=== WARNINGS", json.dumps(final.warnings, indent=1))
    for c in final.calculations:
        print("CALC", c.model_dump_json())


if __name__ == "__main__":
    main()
