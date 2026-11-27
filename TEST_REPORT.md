# Test Report — Financial Research Copilot

Date: 2026-11-23  
Environment: Windows 11, Python 3.11.4, Node.js 26.13, RTX 4060 Laptop GPU (8 GB VRAM), Ollama 0.40.17 (`qwen3-8b-8k`, Apache-2.0).

This report **explicitly separates** deterministic / mock-LLM tests from real-PDF and real-LLM verification. Mock passes are never presented as proof of real LLM quality.

---

## 1. Summary of Executed Tests

| Layer | Type | Scope | Command | Result |
|---|---|---|---|---|
| Backend unit & integration | Deterministic + **Mock LLM** (`ScriptedChatModel`) + Real PDF | Calculators, consistency checks, PDF/chunking, hybrid retrieval & Stage-2 Cross-Encoder reranker (RRF+CE fusion + fallback), LangGraph nodes/routing (7-node & 9-node adaptive Fast Gate), FastAPI endpoints & SSE, A/B/C/D baselines, eval metrics/reports/diffs, v2 guard regression tests, Docker/CI config validation | `cd backend && pytest -q -m "not live_llm"` | **134 passed**, 2 skipped (`live_llm` opt-in) |
| Backend live-LLM pytest | **Real PDF + Real LLM** (`qwen3-8b-8k`, BM25) | Profit after tax YoY calculation & 2012 refusal | `RUN_LIVE_LLM=1 pytest -m live_llm -s -v` | **2 passed** (in 54.20 s; Phase 2 run) |
| Backend 6-scenario E2E eval | **Real HTTP API + Real PDFs + Real `fastembed` + Real LLM** (`qwen3-8b-8k`) | All 6 acceptance scenarios (extraction, YoY calc, risks, refusal, conditional retry, two-bank comparison) | `python scripts/eval_scenarios.py` | **6 / 6 completed** (details in §4 & `docs/eval/real_model_results.md`) |
| Phase 3 Dataset Verification | **Deterministic vs Real PDFs** | All 60 QA items, 137 verbatim PDF quotes, 15 Python-recomputed formulas, 10 refusal absence checks | `python eval/verify_dataset.py` | **60 / 60 passed, 0 errors** |
| Phase 3 P2 Benchmark (Dry-Run) | **No-LLM Pipeline Dry-Run** (`extractive`, `dev` split n=12) | Validates A/B/C harness, schema, metrics & SVG chart generation (strictly tagged `dry_run_extractive`) | `python eval/run_benchmark.py --mode dry-run --split dev --out-prefix dry_run_dev` | **36 / 36 runs completed**, 0 errors (`eval/reports/dry_run_dev/`) |
| Phase 3 P2 Benchmark (Live Dev) | **Real PDFs + Real `fastembed` + Real LLM** (`qwen3-8b-8k`, `dev` split n=12) | Controlled A vs B vs C comparison on development split (36 live LLM runs) | `python eval/run_benchmark.py --mode live --split dev --out-prefix live_qwen3_dev` | **36 / 36 completed**; Rule correctness A `66.7%` → B `91.7%` → C `100.0%` (`eval/reports/dev/`) |
| Phase 3 P2 Benchmark (Live Held-Out Test v1) | **Real PDFs + Real `fastembed` + Real LLM** (`qwen3-8b-8k`, stratified `test` n=30) | Frozen v1 baseline on 30 held-out test items (90 live LLM runs) + 36 optional LLM-judge runs | `python eval/run_benchmark.py --mode live --split test --limit 30 --out-prefix live_qwen3_test30` | **90 / 90 runs (0 errors/timeouts) + 36 / 36 judge runs** (archived in `eval/reports/v1/`) |
| Phase 3 P2 Benchmark (Live Held-Out Test v2) | **Real PDFs + Real `fastembed` + Real LLM** (`qwen3-8b-8k`, exact same 30 `test` items) | Post-fix v2 re-run verifying 4 root-cause fixes (90 live LLM runs + 36 judge runs) | `python eval/run_benchmark.py --mode live --split test --limit 30 --out-prefix live_qwen3_test30_v2` | **90 / 90 runs (0 errors/timeouts) + 36 / 36 judge runs**; C rule correctness **83.3% → 96.7%** (§6) |
| Cloud API Benchmark (`deepseek-v4.1-flash`) | **Real Cloud OpenAI-Compatible API + Real PDFs + `fastembed`** (exact same 30 `test` items) | Cross-model & FinOps verification of A/B/C/D (120 runs + 48 cloud judge runs) | `LLM_MODEL=deepseek-v4.1-flash python eval/run_benchmark.py --mode live --split test --limit 30 --systems adaptive_agent --out-prefix live_deepseek_v41_flash_adaptive_test30` | **120 / 120 runs (0 errors) + 48 / 48 judge runs**; D cuts p50 latency **-42.2%**, LLM calls **-38.8%**, cost **-24.8%** (`\$0.0854`), Judge **66.7%** (§6) |
| Local Adaptive Benchmark (`qwen3-8b-8k`) | **Real PDFs + Real `fastembed` + Real Local LLM** (exact same 30 `test` items) | 4-way A/B/C/D comparison on local 8B (+ 12 local judge runs for D) | `python eval/run_benchmark.py --mode live --split test --limit 30 --systems adaptive_agent --out-prefix live_qwen3_adaptive_test30` | **30 / 30 runs (0 errors) + 12 / 12 judge runs**; D ties C at **96.7%** rule & **100%** calc with **-38.2%** LLM calls, Judge **66.7%** (§6) |
| Stage-2 Cross-Encoder Ablation (Retrieval + Cloud E2E) | **Real PDFs + Real ONNX `jina-reranker-v1-turbo-en`** (n=40 held-out `test` retrieval + n=30 Cloud `B` E2E) | 3-way deterministic retrieval (`RRF` vs `Pure CE` vs `RRF+CE Fusion w=0.4`) + end-to-end Cloud `B` verification | `python eval/benchmark_reranker.py --split test` & `RERANKER_PROVIDER=fastembed python eval/run_benchmark.py --systems rag_tools` | **40/40 retrieval + 30/30 live E2E (0 errors)**: Fusion lifts Hit@1 `70% → 75%`, Hit@6 `90% → 95%`, MRR `79.4% → 82.8%`, Recall `88.8% → 92.5%`; Cloud `B` rule `86.7% → 93.3%` (§6) |
| Backend static lint | Static analysis | Ruff (`E, F, W, I, B, UP`) across `backend/` and `eval/` | `cd backend && ruff check app tests scripts ../eval` | **0 errors** |
| Frontend unit & component | Deterministic (Vitest + Testing Library) | SSE chunk parser, citation link formatting, `AnswerCard` grounded vs. rejected calculation states | `cd frontend && npm test` | **6 passed** (2 files) |
| Frontend lint, typecheck & prod build | Static analysis + TypeScript + Vite | `oxlint`, `tsc -b`, `vite build` | `cd frontend && npx oxlint && npm run typecheck && npm run build` | **0 warnings, 0 errors**; bundle built |
| Browser E2E (live app) | **Real UI + Real API + Real PDFs + Real LLM** | Upload rejection (HTTP 415), document selection, SSE live trace, calculation table, citation click-to-source & PDF page links | Browser session on `http://127.0.0.1:5173` | **Verified** (screenshots in `docs/screenshots/`) |
| Docker / Compose Runtime | **Not executed locally** | Docker Engine is not installed on this Windows host; static config tests pass & `.github/workflows/ci.yml` runs full Ubuntu build/smoke/persistence checks | `docker compose up --build -d` (not run locally) | **Statically validated only** (see §7) |

---

## 2. Backend Automated Test Breakdown (136 tests total: 134 default + 2 opt-in `live_llm`)

| File | Tests | LLM Mode | What is verified |
|---|---|---|---|
| `tests/test_financial_tools.py` | 32 | None (pure Python) | Unit parsing (`USD bn`, `$m`, `HK$ million`, `%`, `bps`), `yoy_growth`, `percent_change`, `ratio`, scale conversion warnings, currency mismatch, zero denominator, missing/NaN values, swapped/same periods, negative base, accounting negatives `(6,776)`, currency-in-text detection, Pydantic tool dispatch. |
| `tests/test_consistency.py` | 3 | None (pure Python) | Stated percentage-change extraction near printed figures and rejection of mismatched calculator inputs (regression test using verbatim HSBC Annual Report p.233 excerpt). |
| `tests/test_pdf_processing.py` | 22 | None (PyMuPDF) | Page numbering, `join_table_rows()`, whitespace cleanup, metadata detection & overrides, rejection of non-PDF / corrupt / image-only / encrypted PDFs, page-anchored chunking, overlap, **table-header preservation on chunk splits**, upload validation (400 / 413 / 415), filename sanitisation, SHA-256 deduplication. |
| `tests/test_retrieval_citations.py` | 13 | None (SQLite FTS5 + HashEmbedder + Mock Reranker) | Safe FTS5 query construction, page accuracy, document scoping, lexical-only & mismatched-embedding fallbacks, Stage-2 Cross-Encoder pure/fused modes & runtime failure fallback, invalid `[E#]` removal, snippet alignment, unverified-number flagging + `%`-formula `100` / punctuation guard. |
| `tests/test_agent_graph.py` | 28 | **Mock** (`ScriptedChatModel`) + Extractive | Real compiled LangGraph structure & conditional edges (default 7-node + 9-node adaptive routing), Fast-Path single-call lookup & 2-call grounded calc, Fast-Gate auto-escalation on ungrounded calc/missing year, deep routing on comparisons/unknown company/future realised periods, retry recovery & bounds, status normalization, budget enforcement, prompt-injection containment, extractive mode. |
| `tests/test_api.py` | 14 | Extractive + **Mock** (`ScriptedChatModel`) | `/api/health`, upload / list / get / file serving / delete, duplicate upload, 400 / 415 rejections, corrupt PDF marked `failed`, metadata `PATCH` + reindex, `/api/search`, request validation (422 / 404 / 409), E2E extractive `/api/agent/ask`, E2E mock-LLM SSE `/api/agent/stream`, SSE error propagation. |
| `tests/test_baselines.py` | 10 | **Mock** (`ScriptedChatModel`) + Extractive | Phase 3 A (`naive_rag`) vs B (`rag_tools`) vs C (`full_agent`) vs D (`adaptive_agent`) isolation, single-round retrieval & no-calculator invariants for A, calculator grounding in B, `fast` & `fast_escalated` route telemetry in D, reported-KPI vs calculation heuristic gating, token accounting, shared citation post-processing. |
| `tests/test_eval_suite.py` | 4 | None (pure Python) | Benchmark dataset schema & split balance (60 items, 12 dev / 48 test), deterministic metric & paired-comparison scoring, SVG chart/Markdown report regeneration, `compare_runs.py` v1-vs-v2 diffing. |
| `tests/test_release_config.py` | 4 | None (static config) | Validates `compose.yaml`, `.github/workflows/ci.yml`, `backend/Dockerfile`, `frontend/Dockerfile`, `frontend/nginx.conf`, Linux dependency markers, and empty-string Docker Compose env var normalization in `Settings`. |
| `tests/test_real_pdfs.py` | 4 | None (**Real PDFs**) | Parses real HSBC Strategic Report 2025 (38 pages) & Standard Chartered FY2025 press release (68 pages); verifies reconstructed HSBC p.16 income-statement rows (`29,907`, `23,131`, `68,274`); verifies verbatim citation snippets against source pages. |
| `tests/test_live_llm.py` | 2 | **Real LLM** (opt-in `RUN_LIVE_LLM=1`) | End-to-end real-LLM + real HSBC PDF verification of Profit After Tax YoY (`-7.47%`, p.16) and 2012 net-profit refusal. |

---

## 3. Real Public Documents Used

Downloaded from official investor-relations pages via `python scripts/download_samples.py` (exact URLs and SHA-256 hashes are recorded in `samples/SOURCES.md`):

1. `hsbc-strategic-report-2025.pdf` — HSBC Holdings plc Strategic Report 2025 (38 pages, 175 chunks; indexed with `fastembed:BAAI/bge-small-en-v1.5` in ~28 s).
2. `hsbc-annual-report-and-accounts-2025.pdf` — HSBC Holdings plc Annual Report and Accounts 2025 (372 pages, 2,055 chunks; indexed in ~4 min 15 s on laptop CPU).
3. `standard-chartered-full-year-2025-press-release.pdf` — Standard Chartered PLC Full Year 2025 Press Release (68 pages, 278 chunks; indexed in ~21 s).

---

## 4. Real-Model Scenario Verification (`qwen3-8b-8k` via Ollama)

Executed against the live FastAPI server (`POST /api/agent/ask`) with `LLM_PROVIDER=openai`, `LLM_MODEL=qwen3-8b-8k`, `LLM_REASONING_EFFORT=none`, `EMBEDDING_PROVIDER=fastembed`. Unedited outputs are saved in [docs/eval/real_model_results.md](docs/eval/real_model_results.md) and [docs/eval/real_model_results.json](docs/eval/real_model_results.json).

| ID | Scenario | Docs | Status | Rounds / Retries / Calls / Time | Observed Output vs. Ground Truth |
|---|---|---|---|---|---|
| **S1** | Simple financial metric extraction: *"What was HSBC's reported profit before tax in 2025?"* | HSBC Strategic Report 2025 | `answered` | 1 / 0 / 4 / 17.1 s | **Correct.** Reported `$29.9bn` (`$29,907m`), citing p.16, p.4, p.3. Verified against PDF p.16 (`Profit before tax \| 29,907 \| 32,309`). |
| **S2** | Multi-year deterministic calculation: *"How did HSBC's profit after tax change year over year from 2024 to 2025?"* | HSBC Strategic Report 2025 | `answered` | 1 / 0 / 5 / 23.7 s | **Correct.** Model called `yoy_growth(23131, 24999, "$m")`; Python computed **-7.47% YoY (2024 → 2025)**, verified grounded against p.16 (`Profit after tax \| 23,131 \| 24,999`). |
| **S3** | Risk factors analysis: *"What are the top and emerging risks highlighted in HSBC's 2025 annual report?"* | HSBC Annual Report 2025 (372 pp) | `answered` | 1 / 0 / 4 / 16.9 s | **Correct.** Identified geopolitical & macroeconomic top risks and digitalisation, financial crime, and ESG emerging risks, citing p.33 and p.34. |
| **S4** | Out-of-scope refusal: *"What was HSBC's net profit in 2012?"* | HSBC Strategic Report 2025 | `insufficient_evidence` | **3 / 2** / 6 / 25.0 s | **Correct.** Deterministic year check forced 2 bounded retries (`refine_queries` × 2), then stopped at the 2-retry cap and stated 2012 data is absent. |
| **S5** | Retrieval retry + calculation self-correction: *"How much did HSBC spend on staff pay in 2025 compared with 2024, in percentage terms?"* | HSBC Annual Report 2025 (372 pp) | `answered` | **2 / 1** / 7 / 42.6 s | **Correct after retry.** Round 1 retrieved UK CEO pay-ratio table (p.233) and computed an erroneous `+20.36%`; consistency & currency grounding flagged it `[ungrounded]`; Node E rejected sufficiency; Node F retried with `"employee compensation and benefits 2024 2025"`; Round 2 retrieved Note 5 (p.296: `19,553` vs `18,465 $m`) and Python computed **+5.89%** (`grounded=True`). |
| **S6** | Multi-document comparison: *"Compare the liquidity risk discussions of HSBC and Standard Chartered."* | HSBC Strategic Report + Standard Chartered FY2025 | `answered` | 1 / 0 / 4 / 20.4 s | **Correct.** Scoped retrieval covered both reports: HSBC going-concern assessment (p.34), HQLA `$702.1bn` (p.17), CET1 `14.9%`; Standard Chartered ILAAP (p.57), LCR `155%` (p.37), CET1 `14.1%`. Explicitly noted HSBC's LCR was not in the retrieved strategic-report passages. |

### Real Failures Found During Testing (and Fixed)

1. **S5 initial failure (archived in `docs/eval/run1_before_consistency_check.md`):** On the first real-model run, `qwen3-8b-8k` misread HSBC Annual Report p.233 (UK median employee pay in £: total pay `69,207` vs. salary `57,500`, both 2025 columns) as 2025 vs. 2024 total staff pay in `USD m` and reported `+20.36%` — even though the same passage explicitly printed `"69,207, a 3.8% increase compared with 2024"`.  
   **Fix:** Added currency-in-text grounding (`currencies_in_text`), stated-change consistency checking (`app/tools/consistency.py`), suppression of ungrounded calculations in final answer markdown, and `staff costs` synonym fallback in `heuristics.py`. Re-running S5 triggered the retry loop and produced the verified Note 5 result (`+5.89%`, p.296).
2. **`test_live_profit_after_tax_yoy` initial failure:** On the first run of `pytest -m live_llm`, `test_live_llm.py` inherited `conftest.py`'s `chunk_size=600` fixture, which split HSBC p.16's income statement between the `2025 | 2024 | 2023` header and the `Profit after tax | 23,131 | 24,999` row. Without column headers, `qwen3-8b-8k` swapped the two years and computed `+8.08%`.  
   **Fix:** Added table column-header preservation on split chunks in `app/ingestion/chunker.py` (with unit test `test_chunk_preserves_table_header_on_split`) and switched `test_live_llm.py` to production chunk defaults (`1200 / 200`). Re-running `RUN_LIVE_LLM=1 pytest -m live_llm -s -v` passed **2 / 2** (`-7.47%`, p.16).
3. **Windows `onnxruntime` access violation (`-1073741819`):** Anaconda's bundled `msvcp140.dll` (14.27) crashed `onnxruntime` 1.32 on import.  
   **Fix:** Preloaded `System32\msvcp140.dll` at package import (`app/__init__.py`) and added a subprocess import probe in `app/retrieval/embeddings.py` so native crashes can never take down the server.

---

## 5. Live Browser UI End-to-End Verification

Tested against `http://127.0.0.1:5173` proxying to FastAPI on `:8000`:

1. **Invalid file upload error handling:** Uploaded `fake-report.pdf` (plain text disguised with `.pdf` extension). Backend returned `HTTP 415`; UI displayed `fake-report.pdf: File content is not a valid PDF (missing %PDF- signature).` in the sidebar alert.
2. **Real-time SSE agent trace & calculation card:**
   - Run 1 (HSBC Strategic Report 2025, PAT YoY): Streamed 6 node events, rendered `Answered with evidence`, displayed `-7.47% YoY (2024 -> 2025)` with `✓ inputs found in cited evidence`, citation `E1` deep-linked to `/api/documents/4dafd0d29552/file#page=16` (`docs/screenshots/02-answer-calculation.png`).
   - Run 2 (HSBC Annual Report 2025, staff pay %, after responsive layout fix at `1280×800`): Streamed all 10 node events including `percent_change(staff pay) = +20.36% [ungrounded]` → `Evidence insufficient` → `Conditional retry` → Round 2 `+5.89%` (`✓ inputs verified in cited evidence`) in `33.86 s`; clicking `E8` highlighted Page 296 in the Sources panel (`docs/screenshots/03-citation-sources.png`).

---

## 6. Phase 3 Controlled RAG Benchmark Summary (`live_qwen3_test30_v2` & v1 → v2 Delta)

Full reproducible tables, Wilson 95% confidence intervals, paired win/loss counts, SVG charts, Before/After diffs, and error analysis live in [eval/reports/BENCHMARK_REPORT.md](eval/reports/BENCHMARK_REPORT.md), [eval/reports/V1_VS_V2_COMPARISON.md](eval/reports/V1_VS_V2_COMPARISON.md), and [eval/reports/ANALYSIS.md](eval/reports/ANALYSIS.md) (frozen v1 archive: [eval/reports/v1/BENCHMARK_REPORT.md](eval/reports/v1/BENCHMARK_REPORT.md)). Raw logs: `live_qwen3_test30.jsonl` (v1, 90 runs) and `live_qwen3_test30_v2.jsonl` (v2, 90 runs).

| Metric Group | Metric (`test` stratified n=30 / system, v2) | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent (v1 → v2) |
|---|---|---:|---:|---:|
| Exact | Calculation Answer Numeric Accuracy | 33.3% (2/6) | 83.3% (5/6) | **100.0% (6/6)** *(100% → 100%)* |
| Exact | Grounded Python Tool Calculation Accuracy | 0.0% (0/6) | 66.7% (4/6) | **100.0% (6/6)** *(100% → 100%)* |
| Exact | All Numeric Items Accuracy (FE + FC) | 66.7% (8/12) | 91.7% (11/12) | **100.0% (12/12)** *(100% → 100%)* |
| Exact | Correct Refusal Rate (`insufficient_evidence`) | 50.0% (3/6) | **83.3% (5/6)** | **83.3% (5/6)** *(83.3% → 83.3%)* |
| Exact | False Refusal Rate *(lower is better)* | **0.0% (0/24)** | 20.8% (5/24) | 4.2% (1/24) *(20.8% → 4.2%)* |
| Exact | Citation Page Hit / Precision | 87.5% / 55.6% | **91.7%** / 60.8% | **91.7% / 61.6%** |
| Exact | Dual-Document Comparison Citation Rate | 83.3% (5/6) | 66.7% (4/6) | **100.0% (6/6)** *(66.7% → 100%)* |
| Exact | Unsupported Numeric Claim Rate *(lower is better)* | 25.0% (6/24) | 16.7% (4/24) | **0.0% (0/24)** *(25.0% → 0.0%)* |
| Retrieval | Evidence Recall@K / Any-Page Hit | 89.6% / 91.7% | 89.6% / 91.7% | **95.8% / 100.0%** |
| Rule-based | Overall Rule Correctness (95% CI) | 70.0% (52–83%) | 83.3% (66–93%) | **96.7% (83–99%)** *(83.3% → 96.7%)* |
| LLM Judge (open-ended n=12) | Pass Rate / Mean Faithfulness (1–5) | 33.3% / 3.33 | 41.7% / 3.33 | **58.3% / 3.58** *(41.7% → 58.3%)* |
| System | Median / Mean / P90 Latency (s) | **10.67 / 11.24 / 14.28** | 10.62 / 11.61 / 16.65 | 23.76 / 25.05 / 30.92 |
| System | Mean LLM Calls / Mean Tokens | **1.00 / 3,105** | 1.20 / 4,002 | 4.53 / 10,178 *(4.77 / 11,847 → 4.53 / 10,178)* |
| System | Error / Timeout Rate | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |

*Note on Cloud & Local 4-Way Adaptive Routing (`D: adaptive_agent`):*
- **Cloud `deepseek-v4.1-flash` 4-way** ([eval/reports/cloud_deepseek_4way/BENCHMARK_REPORT.md](eval/reports/cloud_deepseek_4way/BENCHMARK_REPORT.md), 120 live runs + 48 judge runs, **0 errors**): at DeepSeek peak list rates (`$0.30/1M in`, `$1.20/1M out`; off-peak 50% lower), **A** `70.0%` rule / `33.3%` calc / `4.90s` / `$0.0309` (`$1.03/1k q`), **B** `86.7%` rule / `83.3%` calc / `5.81s` / `$0.0409` (`$1.36/1k q`), **C** `93.3%` rule / `100.0%` calc / `100.0%` refusal / `76.0%` cite prec / `19.56s` (`p50 18.59s`) / `139` calls / `$0.1136` (`$3.79/1k q`), **D** `86.7%` rule / `83.3%` calc / `100.0%` refusal / `0.0%` false refusal / `95.8%` cite hit / `95.83%` Evidence Recall@K / `66.7%` Judge pass (`4.50` F / `4.25` G) / `14.37s` (`p50 10.75s`, **-42.2%**) / `85` calls (**-38.8%**) / `$0.0854` (`$2.85/1k q`, **-24.8%**), route split `fast=13, fast_escalated=8, deep=9`.
- **Local `qwen3-8b-8k` 4-way** ([eval/reports/local_qwen3_4way/BENCHMARK_REPORT.md](eval/reports/local_qwen3_4way/BENCHMARK_REPORT.md), 120 live runs + 48 judge runs, **0 errors**): **D** exactly ties **C** on **96.7% (29/30)** rule correctness & **100.0% (6/6)** calculation accuracy, improves citation page hit **91.7% → 95.8%** and Judge pass **58.3% → 66.7%** (`3.75` F / `3.50` G), cuts LLM calls **-38.2%** (`136 → 84`) and tokens **-18.0%** (`305k → 250k`), route split `fast=12, fast_escalated=9, deep=9`. Live Fast-Path auto-escalation self-correction was observed on `FIN-FC-09` (round-1 `ratio = 50.96% [ungrounded]` → escalated to `reflect` → round-2 grounded `50.96%`). Local wall-clock latency averaged `18.18s` on Q1–Q15 before laptop GPU thermal throttling pushed Q16–Q30 to `34.08s` (`26.13s` overall mean).

- **Stage-2 Cross-Encoder Reranker (`jinaai/jina-reranker-v1-turbo-en`, RRF+CE Rank Fusion `w=0.4`)**:
  - **Deterministic held-out `test` retrieval ablation (n=40 answerable, 0 LLM calls)** ([eval/reports/RERANKER_ABLATION.md](eval/reports/RERANKER_ABLATION.md)): Pure CE (`w=1.0`) suffered prose-over-table regression (`Hit@1 70.0% → 47.5%`, `MRR 79.4% → 65.0%`), whereas **RRF+CE Fusion (`w=0.4`, selected strictly on `dev`)** beat Stage-1 RRF across every ranking metric with zero recall regressions (`+2/-0`): `Hit@1 70.0% → 75.0%`, `Hit@3 87.5% → 90.0%`, `Hit@6 90.0% → 95.0%`, `MRR@6 79.4% → 82.8%`, `Recall@6 88.8% → 92.5%` (CPU latency `39ms → 2,296ms`).
  - **End-to-end Cloud verification (`B: rag_tools` → `B + RRF+CE Reranker`, `deepseek-v4.1-flash`, n=30, 0 errors)** ([eval/reports/RERANKER_E2E_COMPARISON.md](eval/reports/RERANKER_E2E_COMPARISON.md)): rule correctness **`86.7% → 93.3%` (+6.7 pp)**, calculation numeric accuracy **`83.3% → 100.0%`**, correct refusal **`83.3% → 100.0%`**, qualitative risk **`83.3% → 100.0%`**, citation precision **`70.5% → 73.6%` (+3.1 pp)**, mean latency `5.81s → 7.42s` (`+1.61s`), API cost `\$0.0402` (`\$1.34 / 1k q`, zero extra LLM calls).

*Note on remaining held-out items:* `financial_qa_v1.jsonl` contains 48 held-out `test` items; 30 stratified items (6 per category) plus all 12 `dev` items were executed live across local v1, local v2, local adaptive, cloud 3-way, cloud adaptive, and cloud `B+Reranker` (**396 live benchmark runs + 132 judge runs total**, 0 runtime errors), plus all 40 answerable `test` items in deterministic retrieval ablation. The remaining 18 test questions can be appended via `--resume`.

---

## 7. Unverified Areas & Known Limitations

The following were **not** verified in this environment and are documented honestly:

* **Local Docker container build & runtime:** Docker Engine / Docker Desktop / Podman were not installed on the local Windows build host, so `docker compose up --build -d`, `docker compose ps`, and local volume persistence were **not** executed locally. Configuration integrity is verified by `tests/test_release_config.py`, and full Ubuntu container build, Nginx proxy, PDF upload/Q&A, and volume-persistence tests are automated in `.github/workflows/ci.yml` (`integration` job).
* **OpenAI remote embeddings (`EMBEDDING_PROVIDER=openai`):** Code path implemented, not called against a live remote API. Local `fastembed` (`BAAI/bge-small-en-v1.5`), `hash`, and `none` (BM25) were all verified. (Note: OpenAI-compatible cloud *chat/tool-calling* **was** verified live on `deepseek-v4.1-flash` with 90 benchmark runs + 36 judge runs and 0 errors.)
* **Scanned / image-only PDFs:** Intentionally rejected with an explicit error (OCR is out of scope; rejection is unit-tested).
* **Complex multi-header / rotated tables:** `join_table_rows()` and `chunker.py`'s header-carry heuristic handle standard annual-report income statements and note tables well, but nested sub-headers (e.g. quartile × salary/benefits grids like p.233) can still confuse smaller LLMs when no nearby narrative percentage exists to trigger consistency checking.
* **Concurrent embedding + query latency:** `FastEmbedder` serialises calls behind a threading lock; querying while a large 372-page PDF is simultaneously being embedded blocks query embedding until the current batch finishes (observed as 122.9 s in Browser Run 1 vs. 23.7 s when idle).
* **Multi-user / long-horizon stress tests:** Single-user local SQLite MVP; concurrency, auth, and multi-turn conversation memory are out of scope (tracked in [ROADMAP.md](ROADMAP.md)).
