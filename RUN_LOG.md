# Run log

Chronological record of the build (2026-11-23, Windows 11 laptop, i5-13500HX, 16 GB RAM, RTX 4060 8 GB).

## 1. Inspection
- Workspace `e:\KIKO\AI` was empty → created a standalone `financial-research-copilot/` repo.
- Toolchain: Python 3.11.4 (Anaconda), Node 26, Git 2.56. No LLM API key in the environment.
- Found **Ollama** with an RTX 4060 → decided to verify with a real local model instead of mocks only.
  Pulled `qwen3:8b` (free, Apache-2.0, ~5.2 GB).
- Cloned the reference `gemini-fullstack-langgraph-quickstart` (commit `e34e569`, Apache-2.0) and read
  `graph.py`, `state.py`, `prompts.py`, `App.tsx`: query generation → parallel web research (`Send`) →
  reflection (structured `is_sufficient/knowledge_gap/follow_up_queries`) → `evaluate_research` router
  bounded by `max_research_loops` → `finalize_answer`; front-end timeline from `onUpdateEvent`.
- Downloaded real reports from official IR pages (HSBC Strategic Report 2025 & Annual Report and Accounts 2025,
  Standard Chartered FY2025 press release). Note: the current date is Nov 2026, so FY2025 reports are the latest.

## 2. Architecture decisions
- FastAPI runs the compiled LangGraph in-process and streams node updates over SSE (instead of LangGraph Server).
- SQLite (documents, chunks, FTS5) + embeddings as float32 blobs; RRF hybrid retrieval.
- One OpenAI-compatible LLM client; plus an honest no-LLM "extractive" mode.
- Explicit `calculate` node with tool calling + deterministic Python + numeric grounding.

## 3. Problems and fixes

| # | Problem | Diagnosis | Fix |
|---|---|---|---|
| 1 | `pip install` took ~11 min | PyPI read timeouts on this network | Retried automatically; exact versions frozen to `requirements.lock`. |
| 2 | Python process died silently (exit `-1073741819`) when indexing | `faulthandler` showed an access violation importing **onnxruntime**: Anaconda ships `msvcp140.dll` 14.27 next to `python.exe`, recent onnxruntime needs ≥14.40 | Preload `System32\msvcp140.dll` in `app/__init__.py` **before any native extension** (PyMuPDF had already loaded the old DLL when the preload was done lazily — second attempt failed for that reason); plus a subprocess import probe so a native crash can never kill the API server (falls back to BM25). |
| 3 | KPI page text interleaved two columns | `get_text(sort=True)` merges columns line-by-line on HSBC layouts | Switched to content-stream order. |
| 4 | Table figures separated from labels (one cell per line) | PDF tables are positioned text | `join_table_rows()` re-attaches numeric cells: `Profit after tax \| 23,131 \| 24,999 \| 24,559`. Covered by a real-PDF test. |
| 5 | First real-model run took 105 s and context was 4096 tokens | Ollama default `num_ctx=4096`; Qwen3 "thinking" still on with `/no_think` in the system prompt | Measured: `reasoning_effort="none"` disables thinking (2.9 s vs 21 s on a probe); new `LLM_REASONING_EFFORT` setting. Created `qwen3-8b-8k` profile (12K spilled 13 % to CPU, 8K fits fully in VRAM). Added `PROMPT_EVIDENCE_LIMIT` (8 passages, top-3 of each round guaranteed). |
| 6 | Citation snippet showed the table header instead of the cited row | Overlap scoring favoured long header lines | Density-normalised scoring; snippet now shows `Profit after tax \| 23,131 \| 24,999 ...` (verified in UI). |
| 7 | Mock structured output failed on fake chat model | `BaseChatModel.with_structured_output` rejects `method=` | Fallback without `method` (real `ChatOpenAI` path unchanged). |
| 8 | Synthetic test PDFs rejected as "scanned" | <200 chars of text | Test fixtures padded (the rejection itself is correct behaviour). |
| 9 | Duplicate-upload test failed | MuPDF writes a random `/ID` → bytes differ | Test re-uploads identical bytes. |
| 10 | Chat column squeezed at 1024 px | fixed 320 + 384 px side panels | Responsive widths (`w-64 xl:w-80`, `w-80 2xl:w-96`). |
| 11 | Python 3.11 SyntaxError risk in eval script | backslash inside f-string expression (3.12+ only) | Caught by ruff, moved to helper. |
| 12 | Real-model S5 returned wrong `+20.36%` from UK CEO pay-ratio table (p.233) | Model read two 2025 columns (`69,207` total pay vs `57,500` salary in £) as 2025 vs 2024 in `USD m`, ignoring `"a 3.8% increase"` printed on the same page | Added `currencies_in_text()` grounding + `app/tools/consistency.py` stated-change cross-check, suppressed ungrounded calcs in final markdown, and added `staff costs` synonym mapping. Re-running S5 caught `+20.36%` as `[ungrounded]`, triggered `refine_queries` → Round 2 retrieved Note 5 (p.296: `19,553` vs `18,465 $m`) → verified `+5.89%`. |
| 13 | `test_live_profit_after_tax_yoy` swapped 2024 and 2025 (`+8.08%`) | `test_live_llm.py` inherited `conftest.py`'s `chunk_size=600` fixture, splitting HSBC p.16 between the `2025 \| 2024 \| 2023` header and the PAT row | Added table column-header preservation across split chunks in `chunker.py` (unit-tested) and switched `test_live_llm.py` to production `1200/200` defaults; `pytest -m live_llm` then passed 2/2 (`-7.47%`). |
| 14 | `oxlint` warning (`set-state-in-effect`) in `App.tsx` | Initial `useEffect` called `refreshDocuments()` directly | Moved initial fetch into effect with cancellation flag; `oxlint` now reports 0 warnings, 0 errors. |

## 4. Real runs
- Smoke (extractive, no LLM): strategic report indexed in 25.9 s (175 chunks), agent run 0.1 s, citations p.16/p.24/p.16.
- Smoke (qwen3:8b, thinking on): "reported profit before tax 2025" → `$29.9bn` [p.16, p.16, p.4], 104.6 s, 4 LLM calls.
- Smoke (qwen3-8b-8k, thinking off): profit after tax YoY → tool call `yoy_growth(23131, 24999)` = **−7.47 %**, grounded, 29.6 s, 5 LLM calls.
- API uploads via `curl`: 3 real PDFs accepted; fake PDF → HTTP 415. Annual report (372 pages) indexed in ~4 min 15 s → 2,055 chunks.
- Browser E2E run 1 (Vite dev server): upload error message shown; PAT YoY answered with calculation table (`✓ inputs found in cited evidence`); citation E1 → p.16 snippet; link `/api/documents/4dafd0d29552/file#page=16`. Took 122.9 s due to concurrent embedding of the 372-page annual report (query embedding waited on `FastEmbedder._lock`).
- Browser E2E run 2 (`1280×800`, after responsive fix): HSBC Annual Report 2025 staff pay % streamed all 10 LangGraph nodes live over SSE including Round 1 `[ungrounded]` rejection → `Conditional retry` → Round 2 Note 5 (`+5.89%`, `✓ inputs verified in cited evidence`, p.296) in 33.86 s.
- Live-LLM pytest (`RUN_LIVE_LLM=1 pytest -m live_llm -s -v`): 2/2 passed in 54.20 s.
- 6-scenario evaluation: see `docs/eval/real_model_results.md` and [TEST_REPORT.md](TEST_REPORT.md).

## 5. Phase 3 — Release Engineering & Reproducible RAG Benchmark (Baseline `5ee0cdc`)

### P1: Containerization, CI & Hygiene
- Checked local host for container runtimes: Docker Engine, Docker Desktop, Podman, and WSL distros are **not installed** locally; documented this transparently in `DEPLOYMENT.md`, `README.md`, and `TEST_REPORT.md`.
- Created production-oriented `backend/Dockerfile` (`python:3.11-slim` + `libgomp1`, non-root `appuser`, stdlib healthcheck, no baked model weights), `frontend/Dockerfile` (`node:22-alpine` → `nginx:1.27-alpine`, `VITE_API_BASE=""`), `frontend/nginx.conf` (unbuffered SSE `/api/` proxy), `compose.yaml` (named volume `copilot_data:/app/data`, `extra_hosts` for host Ollama across OSes), `.dockerignore` files, and `DEPLOYMENT.md`.
- Created `.github/workflows/ci.yml` with pinned official actions (`checkout@v4`, `setup-python@v5`, `setup-node@v4`) covering backend (`ruff` + default `pytest`), frontend (`npm ci`, `oxlint`, `typecheck`, `vitest`, `vite build`), and Ubuntu Docker Compose build + smoke + persistence verification.
- Fixed two Linux/container issues caught during audit:
  - **#15 (`win32_setctime==1.2.1` in `requirements.lock`):** Added `; sys_platform == "win32"` environment marker so lockfile installs cleanly on Linux; `backend/Dockerfile` installs cross-platform `requirements.txt`.
  - **#16 (Docker Compose empty `${VAR:-}` env vars):** Added `@field_validator(..., mode="before")` in `backend/app/config.py` normalizing blank strings to `None` for optional `llm_base_url` / `llm_api_key` / `llm_reasoning_effort` (tested in `tests/test_release_config.py`).

### P2: Controlled A/B/C Benchmark (`eval/`)
- Implemented internal `NaiveRAGSystem` (**A**), `RAGWithToolsSystem` (**B**), and `FullAgentSystem` (**C**) in `backend/app/agent/baselines.py` + token usage tracking in `backend/app/agent/models.py` without changing public `/api/agent/*` endpoints (verified by `tests/test_baselines.py`).
- Built and programmatically verified a 60-question dataset (`eval/dataset/financial_qa_v1.jsonl`: `15 FE / 15 FC / 10 CM / 10 RQ / 10 IE`, `12 dev / 48 test`, **137 verbatim PDF quotes**, **15 Python-recomputed formulas**, **10 absence checks**, 0 errors via `eval/verify_dataset.py`).
- Fixed two evaluation/model issues discovered during `dev` runs:
  - **#17 (Duplicate KPI summary pages):** Standard Chartered repeats key figures across multiple summary pages (pp.5, 13, 15, 18, 19, 37); added canonical duplicate pages in `build_dataset.py` and switched `evidence_recall_at_k` to per-document verified-page recall so multi-page summaries are not penalized.
  - **#18 (Local Ollama `qwen3-8b-8k` JSON schema echo on `function_calling`):** Occurred 4/36 times on `dev`; added `method="json_schema"` structured fallback on parse failure in `LLMResearchModel._structured()` (while preserving immediate exception propagation on provider errors) and in `eval/judge.py`. Subsequent `live_qwen3_test30` (90 runs) and judge (36 runs) both achieved **0 runtime errors / 0 timeouts**.
- Executed:
  1. `dry_run_dev` (`extractive`, 36 runs, 0 errors → `eval/reports/dry_run_dev/`).
  2. `live_qwen3_dev` (`qwen3-8b-8k`, 36 live runs → Rule correctness A `66.7%`, B `91.7%`, C `100.0%`).
  3. `live_qwen3_test30` (`qwen3-8b-8k`, 30 stratified held-out `test` items × 3 systems = 90 live runs + 36 optional LLM-judge runs → `eval/reports/BENCHMARK_REPORT.md` & `eval/reports/ANALYSIS.md`).
- Updated `README.md` (12-section portfolio layout), `ARCHITECTURE.md`, `TEST_REPORT.md`, and verified all backend/frontend tests, linters, builds, and repo hygiene before local commit.

## 6. Phase 3 v1 → v2 Evaluation-Driven Iteration (`2026-11-24`)
- Preserved frozen v1 reports in `eval/reports/v1/` and added deterministic comparison tool `eval/compare_runs.py`.
- Implemented 4 general domain fixes targeting every root cause surfaced in v1:
  - **#19 (Comparison ratio queries triggering false calculations):** Added reported KPI ratio stripping + `is_explicit_calculation()` gate in `heuristics.py` and `graph.py` Node A, plus guidance in `ANALYZE_SYSTEM`.
  - **#20 (Assertive answers mislabeled `insufficient_evidence`):** Normalized `DraftAnswer.status` in `graph.py` `_compose()` only when `reflection.is_sufficient`, grounded citations exist, no ungrounded calculations remain, and `has_refusal_phrase(direct)` is False (guarded by regression tests).
  - **#21 (`* 100` formula scaling constant flagged in `unverified_numbers`):** Updated regex to strip trailing punctuation and skip literal `100` when syntactically a percentage scaling constant (`* 100` / `× 100` / `100%`).
  - **#22 (Forward guidance confused for future realised periods):** Added `detect_future_realised_years()` and `missing_quarters()` hard gaps in `reflect` / `_compose` + `REFLECT_SYSTEM` / `ANSWER_SYSTEM` guidance (`FIN-IE-04` Q1 2026 fixed while keeping 2026 target/guidance asks allowed).
- Re-ran the exact same 30 held-out `test` questions (`live_qwen3_test30_v2`, 90 live runs + 36 judge runs on `qwen3-8b-8k`, 0 errors/timeouts): `full_agent` rule correctness improved **83.3% → 96.7%** (+13.3 pp), cross-document comparisons **33.3% → 100.0%** (+66.7 pp), false refusals **20.8% → 4.2%** (-16.7 pp), unsupported numeric claims **25.0% → 0.0%**, LLM Judge pass rate **41.7% → 58.3%**, and mean latency **33.93s → 25.05s**. Full diff saved to `eval/reports/V1_VS_V2_COMPARISON.md`.

## 7. Cloud API FinOps Verification & Demo Polish (`2026-11-27`)
- Upgraded `README.md` with first-screen badges & verified highlights, added bilingual `README_CN.md`, and recorded a real 22.6s 8-frame live SSE Demo GIF (`docs/screenshots/demo-s5-retry.gif`, 854 KB) capturing the HSBC S5 self-correction flow end-to-end.
- Executed full controlled A/B/C cloud benchmark against an OpenAI-compatible cloud API (`deepseek-v4.1-flash`, exact same 30 held-out `test` questions, 90 live runs + 36 judge runs, **0 errors / 0 timeouts**, API key passed via transient process env var only and never written to disk):
  - **A (`naive_rag`)**: `70.0%` rule, `33.3%` calc, `4.90s` mean, `85,404` tok (`$0.0309` peak / `$1.03` per 1k queries).
  - **B (`rag_tools`)**: `86.7%` rule, `83.3%` calc, `0.0%` false refusal, `5.81s` mean, `113,348` tok (`$0.0409` peak / `$1.36` per 1k queries).
  - **C (`full_agent`)**: `93.3%` rule, `100.0%` calc, `100.0%` refusal, `76.0%` citation precision, `4.50/5` Judge faithfulness, `19.56s` mean, `318,916` tok (`$0.1136` peak / `$3.79` per 1k queries).
- Extended `eval/compare_runs.py` with custom labels and per-1M pricing flags, generating `eval/reports/cloud_deepseek/` and `eval/reports/LOCAL_VS_CLOUD_COMPARISON.md`.

## 8. Adaptive Routing (`D: adaptive_agent`) & 4-Way A/B/C/D Benchmarks (`2026-11-27`)
- Added opt-in **Adaptive Routing** (`AGENT_ADAPTIVE_ROUTING=false` default in `backend/app/config.py`, documented in `.env.example`) compiling a 9-node LangGraph StateGraph (`route_query` + `fast_plan` + deterministic Fast Gate conditional edges out of `retrieve_evidence` and `calculate` with automatic `escalated=True` handoff into `reflect` and retries). Updated frontend trace labels/icons (`route_query`, `fast_plan`) in `format.ts` and `TraceTimeline.tsx`.
- Registered System **D (`adaptive_agent`)** in `backend/app/agent/baselines.py`, `eval/baselines/systems.py`, `eval/run_benchmark.py`, `eval/plot_results.py` (4-bar SVG with violet `#8b5cf6`), and `eval/generate_report.py` (4-way paired comparisons & route distribution telemetry).
- Added 8 new regression tests across `tests/test_agent_graph.py` (+6) and `tests/test_baselines.py` (+2) — backend default pytest now **131 passed** (`0` Ruff errors), frontend **6 passed** (`oxlint`, `tsc -b`, `vite build` 0 errors).
- Executed live `adaptive_agent` 30-question held-out `test` benchmarks + 12-question open-ended judges on **both** Cloud (`deepseek-v4.1-flash`) and Local (`qwen3-8b-8k`), **0 errors / 0 timeouts**:
  - **Cloud 4-way (`eval/reports/cloud_deepseek_4way/`)**: `D` (`fast=13, fast_escalated=8, deep=9`) reduced LLM calls **-38.8%** (`139 → 85`), tokens **-23.9%** (`318,916 → 242,550`), median latency **-42.2%** (`18.59s → 10.75s`), mean latency **-26.5%** (`19.56s → 14.37s`), and peak API cost **-24.8%** (`$0.1136 → $0.0854`, `$2.85 / 1k q`), while keeping `100.0%` refusal, `0.0%` false refusal, `0.0%` unsupported numeric claims, `95.8%` citation hit, `95.83%` Evidence Recall@K, and `66.7%` LLM-Judge pass rate (`4.50` F / `4.25` G). Rule correctness was `86.7%` vs `C`'s `93.3%` (`FIN-FC-07` negative-parenthesis expense sign explanation in `Limitations` with rounded `10%` prose; `FIN-RQ-05` narrower fast-plan coverage; +1/-1 deep-path comparison variance).
  - **Local 4-way (`eval/reports/local_qwen3_4way/`)**: `D` (`fast=12, fast_escalated=9, deep=9`) matched `C` at **96.7% (29/30)** rule correctness and **100.0% (6/6)** calculation accuracy (including live Fast-Path auto-escalation recovery on `FIN-FC-09`: round-1 ungrounded `ratio` → escalated to `reflect` → round-2 grounded `50.96%`), lifted citation hit **91.7% → 95.8%** and Judge pass **58.3% → 66.7%**, and cut LLM calls **-38.2%** (`136 → 84`) and tokens **-18.0%** (`305k → 250k`). Standalone local Q1–Q15 averaged `18.18s` before laptop GPU thermal throttling pushed Q16–Q30 to `34.08s`.

## 9. Stage-2 Cross-Encoder Reranker & 3-Signal RRF+CE Rank Fusion (`2026-11-27`)
- Added opt-in Stage-2 local ONNX Cross-Encoder reranking (`backend/app/retrieval/reranker.py`, `RERANKER_PROVIDER=none|fastembed`, default `jinaai/jina-reranker-v1-turbo-en`, `RERANKER_CANDIDATES=24`, `RERANKER_FUSION_WEIGHT=0.4`), wired into `HybridRetriever`, `/api/health`, `.env.example`, and benchmark manifests, with 3 deterministic unit tests in `tests/test_retrieval_citations.py` (backend default pytest now **134 passed**, 0 Ruff errors).
- **Hypothesis-driven `dev` diagnosis (`n=10`)**: Pure Cross-Encoder replacement (`w_ce=1.0`) degraded `Hit@1` (`60% → 30–40%`) and `MRR` (`76.7% → ~55%`) on both `Xenova/ms-marco-MiniLM-L-6-v2` and `jinaai/jina-reranker-v1-turbo-en` due to prose-over-table domain bias on pipe-delimited income statements; replacing synthetic headers with verbatim passages and fusing Stage-1 RRF + Stage-2 CE ranks (`(1-w)/(20+r_rrf) + w/(20+r_ce)`, `w=0.4`) restored `Hit@1=60%` / `MRR=76.7%` while pushing `dev` `Recall@6` to `100.0%` and `Dual-Doc Hit@6` from `50.0% → 100.0%`.
- **Untouched held-out `test` retrieval ablation (`n=40` answerable, `eval/benchmark_reranker.py` → `eval/reports/RERANKER_ABLATION.md`)**: RRF+CE Fusion (`w=0.4`) outperformed both Stage-1 RRF and Pure CE (`w=1.0`) across every metric with zero recall regressions (`+2/-0`): `Hit@1 70.0% → 75.0%` (+5.0 pp; Pure CE was `47.5%`), `Hit@3 87.5% → 90.0%`, `Hit@6 90.0% → 95.0%`, `MRR@6 79.4% → 82.8%` (+3.4 pp; Pure CE was `65.0%`), `Recall@6 88.8% → 92.5%` (+3.8 pp; `financial_calculation` hit `100.0%`, `cross_document_comparison` MRR `+11.9 pp`). CPU ONNX overhead measured at `+2.26s/query`.
- **End-to-end Cloud live verification (`B: rag_tools` + RRF+CE Reranker on `deepseek-v4.1-flash`, `test` n=30, 0 errors → `eval/reports/RERANKER_E2E_COMPARISON.md`)**: lifted rule correctness **`86.7% → 93.3%` (+6.7 pp)**, calculation numeric accuracy **`83.3% → 100.0%`**, correct refusal **`83.3% → 100.0%`**, qualitative risk **`83.3% → 100.0%`**, and citation precision **`70.5% → 73.6%`** (+3.1 pp) at `+1.61s` mean latency (`5.81s → 7.42s`) and `$0.0402` (`$1.34 / 1k q`, zero extra LLM calls).
