"""Deterministic 3-way Retrieval Ablation Benchmark:
  1) Stage-1: Hybrid RRF (SQLite FTS5 BM25 + fastembed bge-small-en-v1.5)
  2) Stage-2a: Pure Cross-Encoder Replacement (w_ce = 1.0)
  3) Stage-2b: 3-Signal RRF + Cross-Encoder Rank Fusion (w_ce = 0.4)

Measures exact ranking quality and retrieval latency with ZERO LLM calls on the frozen
SQLite corpus and verified QA dataset:
* Hit@1, Hit@3, Hit@K (gold verified page presence)
* MRR@K (Mean Reciprocal Rank of the highest-ranked gold page)
* Evidence Recall@K (per-document verified-page recall, matching eval/metrics.py)
* Dual-Doc Hit@K (cross-document comparisons hitting BOTH banks' verified pages)
* Mean / p50 / p95 retrieval latency (ms) after explicit warm-up
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from html import escape
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "backend") not in sys.path:
    sys.path.insert(0, str(REPO / "backend"))

from app.config import Settings  # noqa: E402
from app.retrieval.reranker import get_reranker  # noqa: E402
from app.retrieval.retriever import HybridRetriever  # noqa: E402
from app.storage.db import Database  # noqa: E402

DATASET_DEFAULT = REPO / "eval" / "dataset" / "financial_qa_v1.jsonl"


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _eval_retriever(
    retriever: HybridRetriever,
    items: list[dict[str, Any]],
    doc_by_name: dict[str, dict[str, Any]],
    name_by_id: dict[str, str],
    top_k: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for item in items:
        gt_ev = item.get("evidence") or []
        if not gt_ev:
            continue
        gt_pages = {(e["document"], int(e["page"])) for e in gt_ev}
        gt_by_doc: dict[str, set[int]] = {}
        for e in gt_ev:
            gt_by_doc.setdefault(e["document"], set()).add(int(e["page"]))

        doc_ids = [doc_by_name[name]["id"] for name in item["documents"]]
        t0 = time.perf_counter()
        hits = retriever.search(item["question"], doc_ids, top_k=top_k)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        ranked_pages = [(name_by_id.get(h.document_id, h.document_id), int(h.page)) for h in hits]
        first_rank: int | None = None
        for idx, pair in enumerate(ranked_pages, start=1):
            if pair in gt_pages:
                first_rank = idx
                break

        hit_set = set(ranked_pages)
        docs_hit = sum(1 for d, pgs in gt_by_doc.items() if any((d, p) in hit_set for p in pgs))
        recall = docs_hit / len(gt_by_doc)
        dual_hit = (docs_hit == len(gt_by_doc)) if len(gt_by_doc) >= 2 else None

        rows.append(
            {
                "question_id": item["id"],
                "category": item["category"],
                "split": item["split"],
                "first_rank": first_rank,
                "hit_at_1": first_rank == 1,
                "hit_at_3": first_rank is not None and first_rank <= 3,
                "hit_at_k": first_rank is not None,
                "mrr_at_k": (1.0 / first_rank) if first_rank is not None else 0.0,
                "recall_at_k": recall,
                "dual_doc_hit": dual_hit,
                "latency_ms": round(lat_ms, 2),
                "top_pages": [f"{d}:p.{p}" for d, p in ranked_pages[:3]],
            }
        )

    n = len(rows)
    lats = [r["latency_ms"] for r in rows]
    dual_rows = [r for r in rows if r["dual_doc_hit"] is not None]
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in ("factual_extraction", "financial_calculation", "cross_document_comparison", "risk_qualitative"):
        sub = [r for r in rows if r["category"] == cat]
        if sub:
            by_cat[cat] = {
                "count": len(sub),
                "hit_at_1": round(sum(r["hit_at_1"] for r in sub) / len(sub), 4),
                "hit_at_3": round(sum(r["hit_at_3"] for r in sub) / len(sub), 4),
                "hit_at_k": round(sum(r["hit_at_k"] for r in sub) / len(sub), 4),
                "mrr_at_k": round(statistics.mean(r["mrr_at_k"] for r in sub), 4),
                "recall_at_k": round(statistics.mean(r["recall_at_k"] for r in sub), 4),
            }

    return {
        "count": n,
        "hit_at_1": round(sum(r["hit_at_1"] for r in rows) / n, 4) if n else 0.0,
        "hit_at_3": round(sum(r["hit_at_3"] for r in rows) / n, 4) if n else 0.0,
        "hit_at_k": round(sum(r["hit_at_k"] for r in rows) / n, 4) if n else 0.0,
        "mrr_at_k": round(statistics.mean(r["mrr_at_k"] for r in rows), 4) if n else 0.0,
        "recall_at_k": round(statistics.mean(r["recall_at_k"] for r in rows), 4) if n else 0.0,
        "dual_doc_hit_at_k": (
            round(sum(1 for r in dual_rows if r["dual_doc_hit"]) / len(dual_rows), 4) if dual_rows else None
        ),
        "dual_doc_count": len(dual_rows),
        "latency_mean_ms": round(statistics.mean(lats), 2) if lats else 0.0,
        "latency_p50_ms": round(_percentile(lats, 0.50), 2) if lats else 0.0,
        "latency_p95_ms": round(_percentile(lats, 0.95), 2) if lats else 0.0,
        "by_category": by_cat,
        "rows": rows,
    }


def _render_svg(
    base: dict[str, Any],
    pure: dict[str, Any],
    fused: dict[str, Any],
    subtitle: str,
    top_k: int,
    w_ce: float,
) -> str:
    width, height = 860, 410
    pad_l, pad_r, pad_t, pad_b = 64, 24, 96, 68
    chart_w = width - pad_l - pad_r
    chart_h = height - pad_t - pad_b
    groups = ["Hit@1", "Hit@3", f"Hit@{top_k}", f"MRR@{top_k}", f"Recall@{top_k}", f"Dual-Doc\nHit@{top_k}"]

    def _vec(d: dict[str, Any]) -> list[float]:
        return [
            d["hit_at_1"] * 100,
            d["hit_at_3"] * 100,
            d["hit_at_k"] * 100,
            d["mrr_at_k"] * 100,
            d["recall_at_k"] * 100,
            (d["dual_doc_hit_at_k"] or 0.0) * 100,
        ]

    series = [
        (_vec(base), "#64748b", "Stage-1: Hybrid RRF (BM25 + bge-small)"),
        (_vec(pure), "#f59e0b", "Stage-2a: Pure Cross-Encoder (w=1.0)"),
        (_vec(fused), "#0ea5e9", f"Stage-2b: RRF + Cross-Encoder Fusion (w={w_ce:g})"),
    ]
    group_w = chart_w / len(groups)
    bar_w = 27.0
    gap = 5.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="8"/>',
        '<style>text{font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;}</style>',
        f'<text x="{pad_l}" y="28" font-size="16" font-weight="700" fill="#0f172a">Retrieval Ablation: Hybrid RRF vs Pure Cross-Encoder vs RRF+CE Fusion</text>',
        f'<text x="{pad_l}" y="46" font-size="11.5" fill="#64748b">{escape(subtitle)}</text>',
    ]
    lx = pad_l
    for _, col, lbl in series:
        parts.append(f'<rect x="{lx}" y="56" width="11" height="11" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 16}" y="65" font-size="10.8" fill="#334155">{escape(lbl)}</text>')
        lx += int(len(lbl) * 6.0) + 34

    for i in range(6):
        val = 20 * i
        y = pad_t + chart_h - (chart_h * i / 5)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="10.5" fill="#64748b" text-anchor="end">{val}%</text>')

    for gi, gname in enumerate(groups):
        gx = pad_l + gi * group_w + group_w / 2.0
        total_w = len(series) * bar_w + (len(series) - 1) * gap
        start_x = gx - total_w / 2.0
        for si, (vals, col, _) in enumerate(series):
            v = vals[gi]
            bh = (max(0.0, min(v, 100.0)) / 100.0) * chart_h
            bx = start_x + si * (bar_w + gap)
            by = pad_t + chart_h - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" font-size="9.5" font-weight="600" '
                f'fill="#1e293b" text-anchor="middle">{v:.1f}%</text>'
            )
        for li, line in enumerate(gname.split("\n")):
            parts.append(
                f'<text x="{gx:.1f}" y="{pad_t + chart_h + 18 + li * 14:.1f}" font-size="11" '
                f'fill="#334155" text-anchor="middle">{escape(line)}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic 3-way Cross-Encoder retrieval ablation.")
    ap.add_argument("--dataset", default=str(DATASET_DEFAULT))
    ap.add_argument("--split", choices=["dev", "test", "all"], default="test")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--model", default="jinaai/jina-reranker-v1-turbo-en")
    ap.add_argument("--candidates", type=int, default=24)
    ap.add_argument("--fusion-weight", type=float, default=0.4)
    ap.add_argument("--data-dir", default=str(REPO / "backend" / "data"))
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-svg", default=None)
    args = ap.parse_args()

    all_items = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    items = [x for x in all_items if (args.split == "all" or x["split"] == args.split) and x.get("evidence")]

    base_settings = Settings(data_dir=Path(args.data_dir), reranker_provider="none")
    pure_settings = Settings(
        data_dir=Path(args.data_dir),
        reranker_provider="fastembed",
        reranker_model=args.model,
        reranker_candidates=args.candidates,
        reranker_fusion_weight=1.0,
    )
    fused_settings = pure_settings.model_copy(update={"reranker_fusion_weight": args.fusion_weight})

    db = Database(base_settings.db_path)
    ready = {d["original_name"]: d for d in db.list_documents() if d["status"] == "ready"}
    name_by_id = {d["id"]: d["original_name"] for d in ready.values()}

    reranker = get_reranker(fused_settings)
    if reranker is None:
        raise SystemExit(f"Failed to load reranker model {args.model!r}")

    base_ret = HybridRetriever(db, base_settings, reranker=None)
    pure_ret = HybridRetriever(db, pure_settings, reranker=reranker)
    fused_ret = HybridRetriever(db, fused_settings, reranker=reranker)

    for d in ready.values():
        base_ret.search("warm up", [d["id"]], top_k=1)
    reranker.score("warm up", ["warm up document passage"])

    print(
        f"[eval] split={args.split} answerable_n={len(items)} top_k={args.top_k} "
        f"model={args.model} candidates={args.candidates} w_ce={args.fusion_weight}"
    )
    base_res = _eval_retriever(base_ret, items, ready, name_by_id, args.top_k)
    pure_res = _eval_retriever(pure_ret, items, ready, name_by_id, args.top_k)
    fused_res = _eval_retriever(fused_ret, items, ready, name_by_id, args.top_k)

    base_by_q = {r["question_id"]: r for r in base_res["rows"]}
    fused_by_q = {r["question_id"]: r for r in fused_res["rows"]}
    hit1_up = hit1_down = mrr_up = mrr_down = rec_up = rec_down = 0
    notable: list[str] = []
    for qid, rb in base_by_q.items():
        rf = fused_by_q[qid]
        if rf["hit_at_1"] and not rb["hit_at_1"]:
            hit1_up += 1
        elif rb["hit_at_1"] and not rf["hit_at_1"]:
            hit1_down += 1
        if rf["recall_at_k"] > rb["recall_at_k"] + 1e-6:
            rec_up += 1
        elif rf["recall_at_k"] + 1e-6 < rb["recall_at_k"]:
            rec_down += 1
        if rf["mrr_at_k"] > rb["mrr_at_k"] + 1e-6 or rf["recall_at_k"] > rb["recall_at_k"] + 1e-6:
            mrr_up += int(rf["mrr_at_k"] > rb["mrr_at_k"] + 1e-6)
            notable.append(
                f"- **UPGRADED** `{qid}` ({rb['category']}): rank `{rb['first_rank']} -> {rf['first_rank']}`, "
                f"Recall `{rb['recall_at_k']*100:.0f}% -> {rf['recall_at_k']*100:.0f}%`"
            )
        elif rf["mrr_at_k"] + 1e-6 < rb["mrr_at_k"] or rf["recall_at_k"] + 1e-6 < rb["recall_at_k"]:
            mrr_down += int(rf["mrr_at_k"] + 1e-6 < rb["mrr_at_k"])
            notable.append(
                f"- **REGRESSED** `{qid}` ({rb['category']}): rank `{rb['first_rank']} -> {rf['first_rank']}`, "
                f"Recall `{rb['recall_at_k']*100:.0f}% -> {rf['recall_at_k']*100:.0f}%`"
            )

    def _pp(b: float | None, r: float | None) -> str:
        if b is None or r is None:
            return "N/A"
        d = (r - b) * 100.0
        return f"{'+' if d >= 0 else ''}{d:.1f} pp"

    for lbl, res in (
        ("Stage-1 RRF      ", base_res),
        ("Stage-2a Pure CE ", pure_res),
        ("Stage-2b RRF+CE  ", fused_res),
    ):
        print(
            f"{lbl}: Hit@1={res['hit_at_1']*100:5.1f}% Hit@3={res['hit_at_3']*100:5.1f}% "
            f"Hit@{args.top_k}={res['hit_at_k']*100:5.1f}% MRR={res['mrr_at_k']*100:5.1f}% "
            f"Recall={res['recall_at_k']*100:5.1f}% Dual={((res['dual_doc_hit_at_k'] or 0)*100):5.1f}% "
            f"Lat={res['latency_mean_ms']:.1f}ms (p50 {res['latency_p50_ms']:.1f}ms)"
        )
    print(f"Paired (Fused vs RRF): Hit@1 +{hit1_up}/-{hit1_down}, MRR +{mrr_up}/-{mrr_down}, Recall +{rec_up}/-{rec_down}")

    if args.out_json:
        p_json = Path(args.out_json)
        p_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "split": args.split,
            "top_k": args.top_k,
            "reranker_model": args.model,
            "reranker_candidates": args.candidates,
            "fusion_weight": args.fusion_weight,
            "baseline_rrf": base_res,
            "pure_ce": pure_res,
            "fused_rrf_ce": fused_res,
            "paired_fused_vs_rrf": {
                "hit1_up": hit1_up,
                "hit1_down": hit1_down,
                "mrr_up": mrr_up,
                "mrr_down": mrr_down,
                "rec_up": rec_up,
                "rec_down": rec_down,
            },
        }
        p_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.out_svg:
        p_svg = Path(args.out_svg)
        p_svg.parent.mkdir(parents=True, exist_ok=True)
        sub = f"Split: {args.split} (n={len(items)} answerable) · Model: {args.model} (top-{args.candidates} -> top-{args.top_k})"
        p_svg.write_text(_render_svg(base_res, pure_res, fused_res, sub, args.top_k, args.fusion_weight), encoding="utf-8")

    if args.out_md:
        p_md = Path(args.out_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Cross-Encoder Reranker Retrieval Ablation Report",
            "",
            f"> **Dataset:** `{Path(args.dataset).name}` · Held-out Split `{args.split}` · Answerable questions: **{len(items)}**  ",
            f"> **Stage-1 Baseline:** SQLite FTS5 BM25 + `fastembed:BAAI/bge-small-en-v1.5` cosine (RRF `k=60`, `top_k={args.top_k}`)  ",
            f"> **Stage-2a Pure Cross-Encoder (`w_ce=1.0`):** Local ONNX `{args.model}` reranking top `{args.candidates}` Stage-1 candidates directly  ",
            f"> **Stage-2b RRF + Cross-Encoder Fusion (`w_ce={args.fusion_weight:g}`):** 3-signal rank fusion `(1-w)/(20+r_rrf) + w/(20+r_ce)` (selected on `dev`, evaluated untouched on `{args.split}`)",
            "",
            "## 1. Overall Deterministic Retrieval Quality & Latency",
            "",
            "| Metric | Stage-1: Hybrid RRF | Stage-2a: Pure CE (`w=1.0`) | Stage-2b: RRF+CE Fusion (`w=0.4`) | Fusion vs RRF Delta |",
            "|---|---:|---:|---:|---:|",
            f"| **Hit@1** (Gold Page Ranked #1) | {base_res['hit_at_1']*100:.1f}% | {pure_res['hit_at_1']*100:.1f}% | **{fused_res['hit_at_1']*100:.1f}%** | **{_pp(base_res['hit_at_1'], fused_res['hit_at_1'])}** |",
            f"| **Hit@3** (Gold Page in Top-3) | {base_res['hit_at_3']*100:.1f}% | {pure_res['hit_at_3']*100:.1f}% | **{fused_res['hit_at_3']*100:.1f}%** | **{_pp(base_res['hit_at_3'], fused_res['hit_at_3'])}** |",
            f"| **Hit@{args.top_k}** (Any Gold Page in Top-{args.top_k}) | {base_res['hit_at_k']*100:.1f}% | {pure_res['hit_at_k']*100:.1f}% | **{fused_res['hit_at_k']*100:.1f}%** | **{_pp(base_res['hit_at_k'], fused_res['hit_at_k'])}** |",
            f"| **MRR@{args.top_k}** (Mean Reciprocal Rank) | {base_res['mrr_at_k']*100:.1f}% | {pure_res['mrr_at_k']*100:.1f}% | **{fused_res['mrr_at_k']*100:.1f}%** | **{_pp(base_res['mrr_at_k'], fused_res['mrr_at_k'])}** |",
            f"| **Evidence Recall@{args.top_k}** (Per-Doc Gold Recall) | {base_res['recall_at_k']*100:.1f}% | {pure_res['recall_at_k']*100:.1f}% | **{fused_res['recall_at_k']*100:.1f}%** | **{_pp(base_res['recall_at_k'], fused_res['recall_at_k'])}** |",
            f"| **Dual-Doc Hit@{args.top_k}** (Comparison Both Banks, n={base_res['dual_doc_count']}) | {(base_res['dual_doc_hit_at_k'] or 0)*100:.1f}% | {(pure_res['dual_doc_hit_at_k'] or 0)*100:.1f}% | **{(fused_res['dual_doc_hit_at_k'] or 0)*100:.1f}%** | **{_pp(base_res['dual_doc_hit_at_k'], fused_res['dual_doc_hit_at_k'])}** |",
            f"| Retrieval Latency Mean / p50 / p95 (ms) | `{base_res['latency_mean_ms']:.0f}` / `{base_res['latency_p50_ms']:.0f}` / `{base_res['latency_p95_ms']:.0f}` ms | `{pure_res['latency_mean_ms']:.0f}` / `{pure_res['latency_p50_ms']:.0f}` / `{pure_res['latency_p95_ms']:.0f}` ms | `{fused_res['latency_mean_ms']:.0f}` / `{fused_res['latency_p50_ms']:.0f}` / `{fused_res['latency_p95_ms']:.0f}` ms | `+{fused_res['latency_mean_ms'] - base_res['latency_mean_ms']:.0f} ms` |",
            f"| Paired Changes (Fusion vs RRF) | — | — | Hit@1 `+{hit1_up}/-{hit1_down}` · MRR `+{mrr_up}/-{mrr_down}` · Recall `+{rec_up}/-{rec_down}` | — |",
            "",
            "## 2. Category Breakdown (`Hit@1` / `MRR@6` / `Recall@6`)",
            "",
            "| Category | N | Stage-1 Hybrid RRF | Stage-2a Pure CE | Stage-2b RRF+CE Fusion | Fusion vs RRF (MRR / Rec) |",
            "|---|---:|---|---|---|---|",
        ]
        for cat in ("factual_extraction", "financial_calculation", "cross_document_comparison", "risk_qualitative"):
            bc = base_res["by_category"].get(cat)
            pc = pure_res["by_category"].get(cat)
            fc = fused_res["by_category"].get(cat)
            if not bc or not pc or not fc:
                continue
            lines.append(
                f"| `{cat}` | {bc['count']} "
                f"| H@1 {bc['hit_at_1']*100:.1f}% · MRR {bc['mrr_at_k']*100:.1f}% · Rec {bc['recall_at_k']*100:.1f}% "
                f"| H@1 {pc['hit_at_1']*100:.1f}% · MRR {pc['mrr_at_k']*100:.1f}% · Rec {pc['recall_at_k']*100:.1f}% "
                f"| H@1 **{fc['hit_at_1']*100:.1f}%** · MRR **{fc['mrr_at_k']*100:.1f}%** · Rec **{fc['recall_at_k']*100:.1f}%** "
                f"| **{_pp(bc['mrr_at_k'], fc['mrr_at_k'])} / {_pp(bc['recall_at_k'], fc['recall_at_k'])}** |"
            )
        if args.out_svg:
            rel_svg = Path(args.out_svg).name
            lines += ["", "## 3. Comparison Chart", "", f"![reranker_ablation](charts/{rel_svg})"]
        lines += ["", "## 4. Per-Question Changes (RRF+CE Fusion vs Stage-1 RRF)", ""]
        lines += notable[:30] if notable else ["- *(No rank changes observed)*"]
        p_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {p_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
