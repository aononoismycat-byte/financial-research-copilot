"""Fair, resumable benchmark runner comparing A (naive_rag), B (rag_tools), and C (full_agent).

Controls:
* Frozen pre-indexed corpus (verifies all required documents are already `ready`
  in SQLite — never runs concurrent indexing during latency measurement).
* Identical HybridRetriever, embedding model, retrieval_top_k, LLM, temperature.
* Explicit LLM warm-up call before measuring live latency.
* Resumable line-by-line JSONL output (`--resume`).
* Strict separation between `--mode dry-run` (extractive, no LLM) and `--mode live`
  (real LLM endpoint).

Examples:
    # Dry run (no LLM, verifies full pipeline in seconds):
    python eval/run_benchmark.py --mode dry-run --split dev --out-prefix dry_run_dev

    # Real LLM run on held-out test split:
    python eval/run_benchmark.py --mode live --split test --out-prefix live_qwen3_test --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "backend") not in sys.path:
    sys.path.insert(0, str(REPO / "backend"))

from app.agent.baselines import run_eval_system  # noqa: E402
from app.agent.models import ExtractiveResearchModel, build_research_model  # noqa: E402
from app.config import Settings  # noqa: E402
from app.ingestion.pipeline import process_document, register_upload  # noqa: E402
from app.retrieval.retriever import HybridRetriever  # noqa: E402
from app.storage.db import Database  # noqa: E402
from eval.baselines.systems import ALL_EVAL_SYSTEMS, ALL_SYSTEMS  # noqa: E402
from eval.generate_report import build_report  # noqa: E402
from eval.metrics import score_record  # noqa: E402

DATASET_DEFAULT = REPO / "eval" / "dataset" / "financial_qa_v1.jsonl"
SAMPLES_DIR = REPO / "samples"
RESULTS_DIR = REPO / "eval" / "results"


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def _ensure_frozen_corpus(db: Database, settings: Settings, required_names: set[str]) -> dict[str, dict[str, Any]]:
    """Verify required sample PDFs are indexed and ready; index any missing ones BEFORE timing."""
    ready = {d["original_name"]: d for d in db.list_documents() if d["status"] == "ready"}
    for name in sorted(required_names):
        if name in ready:
            continue
        pdf_path = SAMPLES_DIR / name
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing sample PDF {pdf_path}; run python scripts/download_samples.py")
        print(f"[setup] Indexing missing corpus document {name} (outside timed benchmark)...")
        data = pdf_path.read_bytes()
        doc, _ = register_upload(db, settings, name, "application/pdf", data)
        process_document(db, settings, doc["id"])
        updated = db.get_document(doc["id"])
        if not updated or updated["status"] != "ready":
            raise RuntimeError(f"Failed to index {name}: {updated}")
        ready[name] = updated
    return {
        name: {k: ready[name][k] for k in ("id", "original_name", "company", "fiscal_year", "page_count", "chunk_count", "embedding_model", "sha256")}
        for name in sorted(required_names)
    }


def _warmup_model(model: Any) -> float:
    """Issue a tiny warm-up call so cold model load time does not skew question #1."""
    if model.mode != "llm":
        return 0.0
    t0 = time.monotonic()
    try:
        from langchain_core.messages import HumanMessage

        model.chat.invoke([HumanMessage(content="Reply with the single word OK.")])
    except Exception as exc:
        print(f"[warn] warm-up call failed ({exc}); continuing anyway")
    return round(time.monotonic() - t0, 2)


def _select_items(items: list[dict[str, Any]], split: str, categories: list[str] | None, limit: int | None) -> list[dict[str, Any]]:
    selected = [x for x in items if split == "all" or x["split"] == split]
    if categories:
        selected = [x for x in selected if x["category"] in set(categories)]
    if limit is not None and limit < len(selected):
        # Stratified slice across categories so reduced runs stay balanced
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for x in selected:
            by_cat.setdefault(x["category"], []).append(x)
        out: list[dict[str, Any]] = []
        idx = 0
        cat_keys = list(by_cat)
        while len(out) < limit:
            added = False
            for c in cat_keys:
                if idx < len(by_cat[c]) and len(out) < limit:
                    out.append(by_cat[c][idx])
                    added = True
            if not added:
                break
            idx += 1
        selected = out
    return selected


def main() -> int:
    ap = argparse.ArgumentParser(description="Run controlled A/B/C financial QA benchmark.")
    ap.add_argument("--mode", choices=["live", "dry-run"], required=True,
                    help="'live' uses configured LLM; 'dry-run' runs extractive (no LLM) to verify pipeline.")
    ap.add_argument("--dataset", default=str(DATASET_DEFAULT))
    ap.add_argument("--split", choices=["dev", "test", "all"], default="test")
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="Optional stratified cap on number of questions.")
    ap.add_argument("--systems", nargs="+", choices=ALL_EVAL_SYSTEMS, default=ALL_SYSTEMS)
    ap.add_argument("--repeats", type=int, default=1, help="Number of repeat passes per question.")
    ap.add_argument("--data-dir", default=str(REPO / "backend" / "data"))
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--resume", action="store_true", help="Skip (system, question_id, repeat) already in JSONL.")
    ap.add_argument("--generate-report", action="store_true", help="Generate Markdown report & charts upon finish.")
    ap.add_argument("--report-dir", default=str(REPO / "eval" / "reports"))
    ap.add_argument("--price-input-per-1m", type=float, default=None)
    ap.add_argument("--price-output-per-1m", type=float, default=None)
    args = ap.parse_args()

    dataset_path = Path(args.dataset)
    all_items = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    items = _select_items(all_items, args.split, args.categories, args.limit)
    if not items:
        raise SystemExit("No benchmark items matched the requested filters.")

    settings = Settings(data_dir=Path(args.data_dir))
    if args.mode == "dry-run":
        settings.llm_provider = "extractive"
        model: Any = ExtractiveResearchModel()
    else:
        if settings.llm_provider != "openai":
            raise SystemExit("Live benchmark requires LLM_PROVIDER=openai in backend/.env or environment.")
        model = build_research_model(settings)

    db = Database(settings.db_path)
    required_docs = {d for item in items for d in item["documents"]}
    corpus = _ensure_frozen_corpus(db, settings, required_docs)
    retriever = HybridRetriever(db, settings)

    # Pre-warm dense cache for every document so question #1 retrieval latency is not skewed
    for dinfo in corpus.values():
        retriever.search("warm up", [dinfo["id"]], top_k=1)

    warmup_s = _warmup_model(model)
    print(f"[ready] mode={args.mode} model={model.model_name} split={args.split} questions={len(items)} "
          f"systems={args.systems} warmup={warmup_s}s")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = args.out_prefix or f"{args.mode.replace('-', '_')}_{args.split}"
    out_jsonl = RESULTS_DIR / f"{prefix}.jsonl"
    manifest_path = RESULTS_DIR / f"{prefix}_manifest.json"

    completed: set[tuple[str, str, int]] = set()
    if args.resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            completed.add((r["system"], r["question_id"], int(r.get("repeat", 1))))
        print(f"[resume] Found {len(completed)} completed records in {out_jsonl.name}")
    elif out_jsonl.exists() and not args.resume:
        out_jsonl.unlink()

    manifest = {
        "run_type": "live_llm" if args.mode == "live" else "dry_run_extractive",
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "dataset": dataset_path.name,
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest()[:16],
        "split": args.split,
        "question_count": len(items),
        "question_ids": [x["id"] for x in items],
        "systems": args.systems,
        "repeats": args.repeats,
        "llm_provider": settings.llm_provider,
        "llm_model": model.model_name,
        "llm_base_url": settings.llm_base_url,
        "llm_temperature": settings.llm_temperature,
        "llm_reasoning_effort": settings.llm_reasoning_effort,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "reranker_provider": settings.reranker_provider,
        "reranker_model": settings.reranker_model if settings.reranker_provider != "none" else None,
        "reranker_candidates": settings.reranker_candidates if settings.reranker_provider != "none" else None,
        "reranker_fusion_weight": settings.reranker_fusion_weight if settings.reranker_provider != "none" else None,
        "retrieval_top_k": settings.retrieval_top_k,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "warmup_seconds": warmup_s,
        "hardware": f"{platform.system()} {platform.release()} / Python {platform.python_version()}",
        "corpus": corpus,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Controlled sequential execution: run each question across A -> B -> C (keeps hardware thermal state fair)
    total_runs = len(items) * len(args.systems) * args.repeats
    done_runs = len(completed)
    with out_jsonl.open("a", encoding="utf-8") as fh:
        for rep in range(1, args.repeats + 1):
            for item in items:
                docs_payload = [
                    {k: corpus[name][k] for k in ("id", "original_name", "company", "fiscal_year", "page_count")}
                    for name in item["documents"]
                ]
                for sys_id in args.systems:
                    key = (sys_id, item["id"], rep)
                    if key in completed:
                        continue
                    done_runs += 1
                    res = run_eval_system(sys_id, item["question"], docs_payload, model, retriever, settings)
                    record = {
                        "run_type": manifest["run_type"],
                        "question_id": item["id"],
                        "category": item["category"],
                        "split": item["split"],
                        "repeat": rep,
                        **res.model_dump(),
                    }
                    # Keep evidence compact (chunk id, doc, page, score) so JSONL stays light and auditable
                    record["evidence"] = [
                        {"id": e.id, "chunk_id": e.chunk_id, "document_name": e.document_name, "page": e.page, "score": e.score, "round": e.round}
                        for e in res.evidence
                    ]
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fh.flush()
                    sc = score_record(item, record)
                    route_str = f" route={res.route_mode}" if res.route_mode else ""
                    print(
                        f"[{done_runs:03d}/{total_runs:03d}] {sys_id:14s} {item['id']} ({item['category'][:4]}) "
                        f"rule_ok={str(sc['rule_correct']):5s} cite={str(sc['citation_page_hit']):5s} "
                        f"rounds={res.retrieval_rounds} calls={res.llm_calls} {res.total_latency_s:5.1f}s "
                        f"tok={res.total_tokens or '-'}{route_str} tags={sc['error_tags']}",
                        flush=True,
                    )

    manifest["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] Saved raw outputs to {out_jsonl}")

    if args.generate_report:
        build_report(
            dataset_path,
            out_jsonl,
            Path(args.report_dir),
            manifest_path=manifest_path,
            price_in=args.price_input_per_1m,
            price_out=args.price_output_per_1m,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
