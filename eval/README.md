# Evaluation & RAG Baseline Benchmark (`eval/`)

Reproducible benchmark comparing four system configurations on identical real public annual reports (HSBC 2025 & Standard Chartered FY2025):

| ID | Configuration | Workflow | What It Isolates |
|---|---|---|---|
| **A** | `naive_rag` | Query → Single Hybrid Retrieval → Single LLM Answer → Citation Formatting | Baseline single-shot RAG (no planning, no calculation tools, no reflection, no retries) |
| **B** | `rag_tools` | Query → Single Hybrid Retrieval → Financial Calculation / Verification → Final Answer | Value of deterministic Python calculation tools + 3-layer grounding (`value`, `currency`, `consistency.py`) without multi-step orchestration |
| **C** | `full_agent` | 7-node LangGraph StateGraph (Analyze → Plan → Retrieve → Calc → Reflect → Conditional Retry ≤2 → Final Answer) | Additional value of multi-step planning, per-document comparison scoping, deterministic reflection, and conditional retry |
| **D** | `adaptive_agent` | 9-node Adaptive LangGraph StateGraph (Zero-LLM Triage → Fast Plan / Deep Plan → Retrieve → Calc → Fast Gate → Conditional Escalation & Retry ≤2 → Final Answer) | FinOps / latency optimization via Fast-Path short-circuiting while preserving deterministic grounding and escalation safety |

## Controlled Variables & Shared Components

All four configurations share:
- Frozen SQLite corpus (`backend/data/copilot.sqlite3`), PyMuPDF extraction (`join_table_rows()`), and page-anchored chunking (`1200 / 200` with table header carry).
- Identical `HybridRetriever` (SQLite FTS5 BM25 + `fastembed:BAAI/bge-small-en-v1.5` cosine, RRF `k=60`), `retrieval_top_k=6`, and per-question document filters.
- Identical LLM provider/model (`temperature=0`, same timeout & `reasoning_effort`).
- **Shared post-processing (explicitly disclosed):** `validate_citations`, `build_citations`, and `unverified_numbers` telemetry warnings are shared across A, B, and C so citation parsing and unsupported-number measurement are evaluated on identical footing.

## Dataset (`eval/dataset/financial_qa_v1.jsonl`)

**60 independently verified questions** across 5 categories, split into a development set (`dev`, 12 questions, 20%) and a frozen held-out evaluation set (`test`, 48 questions, 80%):

| Category | Total | `dev` | `test` | Verification Method |
|---|---:|---:|---:|---|
| `factual_extraction` | 15 | 3 | 12 | Verbatim quote on exact PDF page |
| `financial_calculation` | 15 | 3 | 12 | PDF inputs + deterministic Python recomputation |
| `cross_document_comparison` | 10 | 2 | 8 | Dual-document verbatim quotes on exact PDF pages |
| `risk_qualitative` | 10 | 2 | 8 | Verbatim quote on exact PDF page + factual key-point rubric |
| `insufficient_evidence` | 10 | 2 | 8 | Programmatic absence check across target PDF(s) |
| **Total** | **60** | **12** | **48** | **137 quotes · 15 formulas · 10 absence checks · 0 errors** |

Verify dataset integrity against downloaded PDFs at any time:

```bash
python scripts/download_samples.py
python eval/verify_dataset.py
```

## Metric Separation (No Blended "Black-Box" Score)

`eval/metrics.py` strictly separates:
1. **Exact / Deterministic Metrics:** calculation answer numeric accuracy, grounded Python tool accuracy, all-numeric accuracy, correct refusal rate, false refusal rate, citation page hit rate & precision, dual-document citation rate, Evidence Recall@K, unsupported numeric claim rate.
2. **Rule-Based Metrics:** key-point rubric recall & category-aware rule correctness (with 95% Wilson confidence intervals and paired win/loss/tie counts).
3. **Optional LLM-as-a-Judge (`eval/judge.py`):** 1–5 faithfulness, completeness, and groundedness for open-ended categories (`cross_document_comparison`, `risk_qualitative`), storing prompt version, judge model ID, rubric criteria, and raw JSONL outputs separately. Never treated as undisputed ground truth; local 8B judge limitations (self-preference bias, coarse calibration) are documented explicitly.
4. **System Performance:** total latency (mean, p50, p90, p95, max), retrieval latency, retrieval rounds, LLM calls, token usage (when reported by the provider), optional API cost (only when explicit `--price-input-per-1m` / `--price-output-per-1m` are given), error & timeout rates.

## Reproducing Runs & Regenerating Reports

```bash
# 1. Pipeline dry-run (no LLM; outputs strictly tagged run_type=dry_run_extractive)
python eval/run_benchmark.py --mode dry-run --split dev --out-prefix dry_run_dev \
  --generate-report --report-dir eval/reports/dry_run_dev

# 2. Live LLM run on dev split (resumable)
python eval/run_benchmark.py --mode live --split dev --out-prefix live_qwen3_dev \
  --resume --generate-report --report-dir eval/reports/dev

# 3. Live LLM run on frozen held-out test split (pass --systems naive_rag rag_tools full_agent adaptive_agent for 4-way)
python eval/run_benchmark.py --mode live --split test --out-prefix live_qwen3_test \
  --systems naive_rag rag_tools full_agent adaptive_agent --resume --generate-report --report-dir eval/reports

# 4. Optional: regenerate metrics, summary.json, SVG charts & BENCHMARK_REPORT.md from saved JSONL (0 LLM calls)
python eval/generate_report.py \
  --results eval/results/live_qwen3_test.jsonl \
  --manifest eval/results/live_qwen3_test_manifest.json \
  --out-dir eval/reports

# 5. Optional: run LLM-as-a-Judge on open-ended categories
python eval/judge.py \
  --results eval/results/live_qwen3_test.jsonl \
  --out eval/results/live_qwen3_test_judge.jsonl
# 6. Compare v1 vs v2 runs deterministically (Before / After / Delta)
python eval/compare_runs.py \
  --v1-results eval/results/live_qwen3_test30.jsonl \
  --v2-results eval/results/live_qwen3_test30_v2.jsonl \
  --v1-judge eval/results/live_qwen3_test30_judge.jsonl \
  --v2-judge eval/results/live_qwen3_test30_v2_judge.jsonl \
  --out eval/reports/V1_VS_V2_COMPARISON.md
# 7. Deterministic Stage-2 Cross-Encoder Retrieval Ablation (0 LLM calls)
python eval/benchmark_reranker.py --split test \
  --model jinaai/jina-reranker-v1-turbo-en --candidates 24 --fusion-weight 0.4 \
  --out-md eval/reports/RERANKER_ABLATION.md \
  --out-json eval/reports/reranker_ablation.json \
  --out-svg eval/reports/charts/reranker_ablation.svg
```

## Directory Layout

- `eval/dataset/` — `build_dataset.py`, frozen `financial_qa_v1.jsonl`
- `eval/baselines/` — `systems.py` (re-exporting A/B/C/D from `backend/app/agent/baselines.py`)
- `eval/results/` — raw per-question JSONL outputs & manifests (`dry_run_*` separated from `live_*`)
- `eval/reports/` — `BENCHMARK_REPORT.md`, `ANALYSIS.md`, `V1_VS_V2_COMPARISON.md`, `LOCAL_VS_CLOUD_COMPARISON.md`, `RERANKER_ABLATION.md`, `RERANKER_E2E_COMPARISON.md`, `summary.json`, `charts/*.svg`, archived `v1/` baseline, `cloud_deepseek/` (3-way), `cloud_deepseek_4way/` (4-way A/B/C/D), and `local_qwen3_4way/` (4-way A/B/C/D)
- `eval/verify_dataset.py`, `eval/metrics.py`, `eval/plot_results.py`, `eval/generate_report.py`, `eval/compare_runs.py`, `eval/benchmark_reranker.py`, `eval/run_benchmark.py`, `eval/judge.py`
