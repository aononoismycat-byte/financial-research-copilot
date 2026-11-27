"""Compare two saved benchmark JSONL runs (e.g. v1 vs v2) deterministically.

Produces a structured Before / After / Delta Markdown report covering:
- Full Agent (C), RAG + Tools (B), and Naive RAG (A) across Exact, Retrieval,
  Rule-based, Optional LLM Judge, Error Taxonomy, and System Performance metrics.
- Per-category breakdown for Full Agent (C).
- Question-level diffs listing every item whose correctness, false_refusal,
  or error_tags changed between v1 and v2 (both upgrades and regressions).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.baselines.systems import ALL_SYSTEMS, SYSTEM_LABELS  # noqa: E402
from eval.metrics import aggregate_system, score_record  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _score_by_sys(
    ds: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    scored_by_sys: dict[str, list[dict[str, Any]]] = {s: [] for s in ALL_SYSTEMS}
    scored_map: dict[tuple[str, str], dict[str, Any]] = {}
    raw_map: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in rows:
        item = ds.get(rec["question_id"])
        if not item:
            continue
        sc = score_record(item, rec)
        scored_by_sys.setdefault(rec["system"], []).append(sc)
        scored_map[(rec["system"], rec["question_id"])] = sc
        raw_map[(rec["system"], rec["question_id"])] = rec
    return scored_by_sys, scored_map, raw_map


def _fmt_rate(m: dict[str, Any] | None) -> str:
    if not m or m.get("rate") is None:
        return "N/A"
    return f"{m['rate'] * 100:.1f}% ({m['hits']}/{m['total']})"


def _fmt_pp(m1: dict[str, Any] | None, m2: dict[str, Any] | None) -> str:
    if not m1 or not m2 or m1.get("rate") is None or m2.get("rate") is None:
        return "—"
    diff = (m2["rate"] - m1["rate"]) * 100.0
    if abs(diff) < 1e-6:
        return "0.0 pp"
    return f"{'+' if diff > 0 else ''}{diff:.1f} pp"


def _fmt_pct_val(val: float | None) -> str:
    return "N/A" if val is None else f"{val * 100:.1f}%"


def _fmt_pp_val(v1: float | None, v2: float | None) -> str:
    if v1 is None or v2 is None:
        return "—"
    diff = (v2 - v1) * 100.0
    if abs(diff) < 1e-6:
        return "0.0 pp"
    return f"{'+' if diff > 0 else ''}{diff:.1f} pp"


def _fmt_num(val: float | None, suffix: str = "", digits: int = 2) -> str:
    return "N/A" if val is None else f"{val:.{digits}f}{suffix}"


def _fmt_num_delta(v1: float | None, v2: float | None, suffix: str = "", digits: int = 2) -> str:
    if v1 is None or v2 is None:
        return "—"
    diff = v2 - v1
    if abs(diff) < 1e-6:
        return f"0.{ '0' * digits }{suffix}" if digits else f"0{suffix}"
    return f"{'+' if diff > 0 else ''}{diff:.{digits}f}{suffix}"


def _judge_agg(judge_path: Path | None, systems: list[str]) -> dict[str, dict[str, Any]]:
    if not judge_path or not judge_path.exists():
        return {}
    rows = _load_jsonl(judge_path)
    out: dict[str, dict[str, Any]] = {}
    for s in systems:
        sub = [r for r in rows if r.get("system") == s and r.get("result")]
        if sub:
            out[s] = {
                "count": len(sub),
                "judge_model": sub[0].get("judge_model"),
                "pass_rate": round(sum(1 for r in sub if r["result"]["verdict"] == "pass") / len(sub), 4),
                "faithfulness_mean": round(sum(r["result"]["faithfulness"] for r in sub) / len(sub), 2),
                "completeness_mean": round(sum(r["result"]["completeness"] for r in sub) / len(sub), 2),
                "groundedness_mean": round(sum(r["result"]["groundedness"] for r in sub) / len(sub), 2),
            }
    return out


def compare_runs(
    dataset_path: Path,
    v1_results: Path,
    v2_results: Path,
    out_md: Path,
    v1_judge: Path | None = None,
    v2_judge: Path | None = None,
    title: str = "Evaluation-Driven Iteration Report — v1 (Baseline) vs v2 (Post-Fix)",
    label1: str = "Before (v1)",
    label2: str = "After (v2)",
    price1_in: float | None = None,
    price1_out: float | None = None,
    price2_in: float | None = None,
    price2_out: float | None = None,
) -> dict[str, Any]:
    """Compare two benchmark JSONL runs and write a reproducible Markdown comparison."""
    ds = {x["id"]: x for x in _load_jsonl(dataset_path)}
    rows1 = _load_jsonl(v1_results)
    rows2 = _load_jsonl(v2_results)

    sb1, sm1, raw1 = _score_by_sys(ds, rows1)
    sb2, sm2, raw2 = _score_by_sys(ds, rows2)

    active = [s for s in ALL_SYSTEMS if sb1.get(s) and sb2.get(s)]
    q_ids_1 = {r["question_id"] for r in rows1}
    q_ids_2 = {r["question_id"] for r in rows2}
    common_qids = sorted(q_ids_1 & q_ids_2)

    agg1 = {s: aggregate_system(sb1[s], price1_in, price1_out) for s in active}
    agg2 = {s: aggregate_system(sb2[s], price2_in, price2_out) for s in active}
    j1 = _judge_agg(v1_judge, active)
    j2 = _judge_agg(v2_judge, active)

    lines: list[str] = [
        f"# {title}",
        "",
        f"> **Dataset:** `{dataset_path.name}` · Common evaluated questions per system: **{len(common_qids)}**  ",
        f"> **{label1} Raw:** `{v1_results.as_posix()}` ({len(rows1)} rows)  ",
        f"> **{label2} Raw:** `{v2_results.as_posix()}` ({len(rows2)} rows)  ",
        "> **Scoring invariance:** Both runs are scored identically by `eval/metrics.py` against frozen ground truth.",
        "",
    ]

    # Headline summary across all systems, starting with full_agent (C) first
    ordered = [s for s in ("full_agent", "rag_tools", "naive_rag") if s in active]
    for s in ordered:
        a1, a2 = agg1[s], agg2[s]
        e1, e2 = a1["exact_metrics"], a2["exact_metrics"]
        r1, r2 = a1["retrieval_metrics"], a2["retrieval_metrics"]
        rb1, rb2 = a1["rule_based_metrics"], a2["rule_based_metrics"]
        p1, p2 = a1["performance_metrics"], a2["performance_metrics"]
        c1_str = f"${p1['estimated_cost_usd']:.4f}" if p1["estimated_cost_usd"] is not None else "$0.00 (local)"
        c2_str = f"${p2['estimated_cost_usd']:.4f}" if p2["estimated_cost_usd"] is not None else "$0.00 (local)"
        c2_per_1k = (
            f"${(p2['estimated_cost_usd'] / max(a2['count'], 1)) * 1000:.2f} / 1k q"
            if p2["estimated_cost_usd"] is not None
            else "$0.00 / 1k q"
        )

        lines += [
            f"## {SYSTEM_LABELS[s]} — {label1} vs {label2}",
            "",
            f"| Metric Group | Metric | {label1} | {label2} | Delta |",
            "|---|---|---:|---:|---:|",
            f"| Exact | Calculation Answer Numeric Accuracy | {_fmt_rate(e1['calc_answer_numeric_accuracy'])} | {_fmt_rate(e2['calc_answer_numeric_accuracy'])} | {_fmt_pp(e1['calc_answer_numeric_accuracy'], e2['calc_answer_numeric_accuracy'])} |",
            f"| Exact | Grounded Python Tool Accuracy | {_fmt_rate(e1['calc_tool_grounded_accuracy'])} | {_fmt_rate(e2['calc_tool_grounded_accuracy'])} | {_fmt_pp(e1['calc_tool_grounded_accuracy'], e2['calc_tool_grounded_accuracy'])} |",
            f"| Exact | All Numeric Items Accuracy (FE + FC) | {_fmt_rate(e1['all_numeric_accuracy'])} | {_fmt_rate(e2['all_numeric_accuracy'])} | {_fmt_pp(e1['all_numeric_accuracy'], e2['all_numeric_accuracy'])} |",
            f"| Exact | Correct Refusal Rate (`insufficient_evidence`) | {_fmt_rate(e1['correct_refusal_rate'])} | {_fmt_rate(e2['correct_refusal_rate'])} | {_fmt_pp(e1['correct_refusal_rate'], e2['correct_refusal_rate'])} |",
            f"| Exact | False Refusal Rate *(lower is better)* | {_fmt_rate(e1['false_refusal_rate'])} | {_fmt_rate(e2['false_refusal_rate'])} | {_fmt_pp(e1['false_refusal_rate'], e2['false_refusal_rate'])} |",
            f"| Exact | Citation Page Hit Rate | {_fmt_rate(e1['citation_page_hit_rate'])} | {_fmt_rate(e2['citation_page_hit_rate'])} | {_fmt_pp(e1['citation_page_hit_rate'], e2['citation_page_hit_rate'])} |",
            f"| Exact | Citation Page Precision (mean) | {_fmt_pct_val(e1['citation_page_precision_mean'])} | {_fmt_pct_val(e2['citation_page_precision_mean'])} | {_fmt_pp_val(e1['citation_page_precision_mean'], e2['citation_page_precision_mean'])} |",
            f"| Exact | Dual-Document Citation Rate | {_fmt_rate(e1['dual_doc_citation_rate'])} | {_fmt_rate(e2['dual_doc_citation_rate'])} | {_fmt_pp(e1['dual_doc_citation_rate'], e2['dual_doc_citation_rate'])} |",
            f"| Exact | Unsupported Numeric Claim Rate *(lower is better)* | {_fmt_rate(e1['unsupported_numeric_claim_rate'])} | {_fmt_rate(e2['unsupported_numeric_claim_rate'])} | {_fmt_pp(e1['unsupported_numeric_claim_rate'], e2['unsupported_numeric_claim_rate'])} |",
            f"| Retrieval | Evidence Recall@K (mean) | {_fmt_pct_val(r1['evidence_recall_at_k_mean'])} | {_fmt_pct_val(r2['evidence_recall_at_k_mean'])} | {_fmt_pp_val(r1['evidence_recall_at_k_mean'], r2['evidence_recall_at_k_mean'])} |",
            f"| Retrieval | Evidence Any-Page Hit Rate | {_fmt_rate(r1['evidence_any_hit_rate'])} | {_fmt_rate(r2['evidence_any_hit_rate'])} | {_fmt_pp(r1['evidence_any_hit_rate'], r2['evidence_any_hit_rate'])} |",
            f"| Rule-based | Overall Category-Aware Rule Correctness | {_fmt_rate(rb1['overall_rule_correct'])} | {_fmt_rate(rb2['overall_rule_correct'])} | {_fmt_pp(rb1['overall_rule_correct'], rb2['overall_rule_correct'])} |",
            f"| Rule-based | Key-Point Rubric Recall (mean) | {_fmt_pct_val(rb1['key_point_recall_mean'])} | {_fmt_pct_val(rb2['key_point_recall_mean'])} | {_fmt_pp_val(rb1['key_point_recall_mean'], rb2['key_point_recall_mean'])} |",
            f"| System | Mean Latency (s) | {_fmt_num(p1['latency_mean_s'], 's')} | {_fmt_num(p2['latency_mean_s'], 's')} | {_fmt_num_delta(p1['latency_mean_s'], p2['latency_mean_s'], 's')} |",
            f"| System | Median Latency p50 (s) | {_fmt_num(p1['latency_p50_s'], 's')} | {_fmt_num(p2['latency_p50_s'], 's')} | {_fmt_num_delta(p1['latency_p50_s'], p2['latency_p50_s'], 's')} |",
            f"| System | Mean LLM Calls / Tokens per Q | {_fmt_num(p1['llm_calls_mean'])} / {int(p1['total_tokens_mean'] or 0):,} | {_fmt_num(p2['llm_calls_mean'])} / {int(p2['total_tokens_mean'] or 0):,} | {_fmt_num_delta(p1['llm_calls_mean'], p2['llm_calls_mean'])} / {_fmt_num_delta(p1['total_tokens_mean'], p2['total_tokens_mean'], '', 0)} |",
            f"| System | Estimated API Cost (total / per 1k Q) | {c1_str} | {c2_str} ({c2_per_1k}) | — |",
            f"| System | Error Rate | {_fmt_rate(p1['error_rate'])} | {_fmt_rate(p2['error_rate'])} | {_fmt_pp(p1['error_rate'], p2['error_rate'])} |",
            "",
        ]

        # Per-category table & error taxonomy for full_agent and rag_tools
        lines += [
            f"### {SYSTEM_LABELS[s]} — Category Correctness & Failure Modes",
            "",
            f"| Category | {label1} Rule | {label2} Rule | Delta | {label1} Cite Hit | {label2} Cite Hit |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for cat in ("factual_extraction", "financial_calculation", "cross_document_comparison", "risk_qualitative", "insufficient_evidence"):
            c1 = a1["by_category"].get(cat, {})
            c2 = a2["by_category"].get(cat, {})
            if not c1 and not c2:
                continue
            cit1 = _fmt_rate(c1.get("citation_page_hit")) if cat != "insufficient_evidence" else "—"
            cit2 = _fmt_rate(c2.get("citation_page_hit")) if cat != "insufficient_evidence" else "—"
            lines.append(
                f"| `{cat}` | {_fmt_rate(c1.get('rule_correct'))} | {_fmt_rate(c2.get('rule_correct'))} | "
                f"{_fmt_pp(c1.get('rule_correct'), c2.get('rule_correct'))} | {cit1} | {cit2} |"
            )
        lines.append("")

        all_tags = sorted(set(a1["error_taxonomy"]) | set(a2["error_taxonomy"]))
        if all_tags:
            lines += [
                f"| Failure Mode Tag | {label1} | {label2} | Delta |",
                "|---|---:|---:|---:|",
            ]
            for tag in all_tags:
                t1 = a1["error_taxonomy"].get(tag, 0)
                t2 = a2["error_taxonomy"].get(tag, 0)
                dt = t2 - t1
                lines.append(f"| `{tag}` | {t1} | {t2} | {'+' if dt > 0 else ''}{dt} |")
            lines.append("")

    # Optional LLM Judge comparison
    if j1 and j2:
        lines += [
            "## Optional LLM-as-a-Judge Comparison (Open-Ended Categories, Exploratory Only)",
            "",
            f"| System | {label1} Pass Rate (F / C / G) | {label2} Pass Rate (F / C / G) | Delta Pass Rate |",
            "|---|---|---|---|",
        ]
        for s in active:
            x1, x2 = j1.get(s), j2.get(s)
            if x1 and x2:
                dp = (x2["pass_rate"] - x1["pass_rate"]) * 100.0
                lines.append(
                    f"| {SYSTEM_LABELS[s]} | {x1['pass_rate']*100:.1f}% ({x1['faithfulness_mean']} / {x1['completeness_mean']} / {x1['groundedness_mean']}) | "
                    f"{x2['pass_rate']*100:.1f}% ({x2['faithfulness_mean']} / {x2['completeness_mean']} / {x2['groundedness_mean']}) | "
                    f"{'+' if dp > 0 else ''}{dp:.1f} pp |"
                )
        lines.append("")

    # Per-question diffs across all systems
    lines += ["## Question-Level Outcome Changes (Upgrades & Regressions)", ""]
    any_diff = False
    for s in ordered:
        diffs: list[str] = []
        for qid in common_qids:
            s1, s2 = sm1.get((s, qid)), sm2.get((s, qid))
            if not s1 or not s2:
                continue
            r1_ok, r2_ok = s1["rule_correct"], s2["rule_correct"]
            st1 = (raw1[(s, qid)].get("answer") or {}).get("status")
            st2 = (raw2[(s, qid)].get("answer") or {}).get("status")
            tags1 = s1["error_tags"]
            tags2 = s2["error_tags"]
            if (r1_ok != r2_ok) or (st1 != st2) or (tags1 != tags2):
                kind = "UPGRADED" if (not r1_ok and r2_ok) else ("REGRESSED" if (r1_ok and not r2_ok) else "CHANGED")
                diffs.append(
                    f"- **{kind}** `{qid}` ({ds[qid]['category']}): "
                    f"rule `{r1_ok}->{r2_ok}`, status `{st1}->{st2}`, tags `{tags1} -> {tags2}`"
                )
        if diffs:
            any_diff = True
            lines.append(f"### {SYSTEM_LABELS[s]} ({len(diffs)} changed item(s))")
            lines.extend(diffs)
            lines.append("")
    if not any_diff:
        lines.append("*(No per-question outcome changes detected.)*")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")
    return {"common_questions": len(common_qids), "v1": agg1, "v2": agg2}


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare two benchmark JSONL runs (e.g. v1 vs v2 or local vs cloud).")
    ap.add_argument("--dataset", default=str(REPO / "eval" / "dataset" / "financial_qa_v1.jsonl"))
    ap.add_argument("--v1-results", required=True)
    ap.add_argument("--v2-results", required=True)
    ap.add_argument("--v1-judge", default=None)
    ap.add_argument("--v2-judge", default=None)
    ap.add_argument("--title", default="Evaluation-Driven Iteration Report — v1 (Baseline) vs v2 (Post-Fix)")
    ap.add_argument("--label1", default="Before (v1)")
    ap.add_argument("--label2", default="After (v2)")
    ap.add_argument("--price1-in", type=float, default=None)
    ap.add_argument("--price1-out", type=float, default=None)
    ap.add_argument("--price2-in", type=float, default=None)
    ap.add_argument("--price2-out", type=float, default=None)
    ap.add_argument("--out", default=str(REPO / "eval" / "reports" / "V1_VS_V2_COMPARISON.md"))
    args = ap.parse_args()
    compare_runs(
        Path(args.dataset),
        Path(args.v1_results),
        Path(args.v2_results),
        Path(args.out),
        Path(args.v1_judge) if args.v1_judge else None,
        Path(args.v2_judge) if args.v2_judge else None,
        title=args.title,
        label1=args.label1,
        label2=args.label2,
        price1_in=args.price1_in,
        price1_out=args.price1_out,
        price2_in=args.price2_in,
        price2_out=args.price2_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
