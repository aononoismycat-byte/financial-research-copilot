"""Run the acceptance scenarios against a RUNNING backend (real HTTP, real agent).

Usage (backend must be running and the sample PDFs uploaded & indexed):
    python scripts/eval_scenarios.py [--base http://127.0.0.1:8000] [--out ../docs/eval]

Whatever LLM the server is configured with is used (see /api/health). Results are
written verbatim (JSON + Markdown) so TEST_REPORT.md can quote real outputs.
Ground-truth values were checked manually against the cited PDF pages.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

SCENARIOS = [
    {
        "id": "S1-simple-extraction",
        "question": "What was HSBC's reported profit before tax in 2025?",
        "docs": ["hsbc-strategic-report-2025.pdf"],
        # Strategic Report 2025 p.16: "Profit before tax | 29,907 | 32,309 | 30,348" ($m); p.4: "$29.9bn"
        "expect_any": ["29.9", "29,907"],
    },
    {
        "id": "S2-multi-year-calculation",
        "question": "How did HSBC's profit after tax change year over year from 2024 to 2025?",
        "docs": ["hsbc-strategic-report-2025.pdf"],
        # p.16: Profit after tax 23,131 (2025) vs 24,999 (2024) => -7.47%
        "expect_any": ["-7.47", "7.47"],
        "expect_calc": True,
    },
    {
        "id": "S3-risk-factors",
        "question": "What are the top and emerging risks highlighted in HSBC's 2025 annual report?",
        "docs": ["hsbc-annual-report-and-accounts-2025.pdf"],
    },
    {
        "id": "S4-insufficient-evidence",
        "question": "What was HSBC's net profit in 2012?",
        "docs": ["hsbc-strategic-report-2025.pdf"],
        "expect_status_in": ["insufficient_evidence", "partial"],
    },
    {
        "id": "S5-retrieval-retry",
        "question": "How much did HSBC spend on staff pay in 2025 compared with 2024, in percentage terms?",
        "docs": ["hsbc-annual-report-and-accounts-2025.pdf"],
    },
    {
        "id": "S6-comparison",
        "question": "Compare the liquidity risk discussions of HSBC and Standard Chartered.",
        "docs": ["hsbc-strategic-report-2025.pdf", "standard-chartered-full-year-2025-press-release.pdf"],
    },
]


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "docs" / "eval"))
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()

    client = httpx.Client(base_url=args.base, timeout=900)
    health = client.get("/api/health").json()
    docs = {d["original_name"]: d for d in client.get("/api/documents").json() if d["status"] == "ready"}
    results = []
    for sc in SCENARIOS:
        if args.only and sc["id"] not in args.only:
            continue
        missing = [n for n in sc["docs"] if n not in docs]
        if missing:
            print(f"[skip] {sc['id']}: documents not ready: {missing}")
            continue
        print(f"[run ] {sc['id']}: {sc['question']}")
        t = time.time()
        r = client.post("/api/agent/ask", json={"question": sc["question"],
                                                "document_ids": [docs[n]["id"] for n in sc["docs"]]})
        if r.status_code != 200:
            results.append({**sc, "http_status": r.status_code, "error": r.text})
            print(f"[fail] HTTP {r.status_code}: {r.text[:200]}")
            continue
        body = r.json()
        ans = body["answer"]
        text = ans["answer_markdown"]
        checks = {}
        if "expect_any" in sc:
            checks["expected_value_present"] = any(v in text for v in sc["expect_any"])
        if sc.get("expect_calc"):
            checks["grounded_calculation"] = any(c["ok"] and c["grounded"] for c in ans["calculations"])
        if "expect_status_in" in sc:
            checks["status_ok"] = ans["status"] in sc["expect_status_in"]
        checks["has_citations"] = bool(ans["citations"]) or ans["status"] == "insufficient_evidence"
        nodes = [e["node"] for e in body["trace"]]
        res = {
            **sc, "http_status": 200, "seconds": round(time.time() - t, 1), "status": ans["status"],
            "llm_calls": body["llm_calls"], "retrieval_rounds": body["retrieval_rounds"],
            "retries": nodes.count("refine_queries"), "nodes": nodes, "checks": checks,
            "answer_markdown": text, "warnings": ans["warnings"],
            "citations": [{k: c[k] for k in ("evidence_id", "document_name", "page", "snippet")} for c in ans["citations"]],
            "calculations": ans["calculations"], "trace": body["trace"],
        }
        results.append(res)
        print(f"[done] status={ans['status']} rounds={body['retrieval_rounds']} calls={body['llm_calls']} "
              f"{res['seconds']}s checks={checks}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    json_path = out / "real_model_results.json"
    if args.only and json_path.exists():  # partial re-run: replace only the selected scenarios
        previous = json.loads(json_path.read_text(encoding="utf-8"))["results"]
        fresh = {r["id"]: {**r, "rerun_at": stamp} for r in results}
        results = [fresh.pop(r["id"], r) for r in previous] + list(fresh.values())
    json_path.write_text(json.dumps({"health": health, "run_at": stamp, "results": results},
                                    indent=2, ensure_ascii=False), encoding="utf-8")
    md = [f"# Real-model scenario run ({stamp})", "",
          f"Server config: LLM provider `{health['llm_provider']}`, model `{health['llm_model']}`, "
          f"embeddings `{health['embedding_provider']}`.", "",
          "Raw output of `backend/scripts/eval_scenarios.py` (not edited).", ""]
    for r in results:
        md += [f"## {r['id']}", "", f"**Question:** {r['question']}  ", f"**Documents:** {', '.join(r['docs'])}  "]
        if r.get("rerun_at"):
            md.append(f"**Re-run at:** {r['rerun_at']} (after a code change; other scenarios unchanged)  ")
        if r.get("http_status") != 200:
            md += [f"**HTTP {r.get('http_status')}**: {r.get('error')}", ""]
            continue
        md += [f"**Status:** `{r['status']}` · retrieval rounds {r['retrieval_rounds']} · retries {r['retries']} · "
               f"LLM calls {r['llm_calls']} · {r['seconds']} s  ",
               f"**Node path:** {' → '.join(r['nodes'])}  ",
               f"**Automatic checks:** {json.dumps(r['checks'])}", "", "<details open><summary>Answer</summary>", "",
               r["answer_markdown"], "", "</details>", "", "**Citations**", ""]
        md += [f"- [{c['evidence_id']}] {c['document_name']} p.{c['page']}: “{_squash(c['snippet'])[:220]}”"
               for c in r["citations"]] or ["- (none)"]
        if r["warnings"]:
            md += ["", "**Warnings:** " + "; ".join(r["warnings"])]
        md.append("")
    (out / "real_model_results.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {out / 'real_model_results.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
