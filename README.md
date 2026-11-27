# Financial Research Copilot

<p align="left">
  <strong>English</strong> | <a href="README_CN.md">简体中文</a>
</p>

<!-- Uncomment after pushing to GitHub (replace <owner>/<repo>):
[![CI](https://github.com/<owner>/<repo>/actions/workflows/ci.yml/badge.svg)](https://github.com/<owner>/<repo>/actions/workflows/ci.yml)
-->
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20SSE-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x%20StateGraph-1C3C3C)
![React](https://img.shields.io/badge/React-19%20%2B%20TypeScript-61DAFB?logo=react&logoColor=000000)
![Docker](https://img.shields.io/badge/Docker-Compose%20%2B%20Nginx-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Automated%20Tests-140%20Passing-2EA44F)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)
![License](https://img.shields.io/badge/License-MIT%20(PyMuPDF%20AGPL--3.0)-yellow)

**An auditable, LangGraph-orchestrated financial document research agent** that turns raw corporate annual reports (PDF) into page-cited analysis, deterministic Python financial calculations, and honest refusals when evidence is missing. Built with **LangGraph · FastAPI · React/TypeScript · SQLite FTS5 + local ONNX embeddings · PyMuPDF**, packaged for private Docker/Nginx deployment with GitHub Actions CI, optional **Adaptive Fast/Deep Routing**, and a reproducible 60-question A/B/C/D RAG benchmark.

### Key Highlights (Verified Results)

| Dimension | Verified Result (Real Public Annual Reports — HSBC & Standard Chartered FY2025) |
|---|---|
| **Overall Accuracy vs Naive RAG** | **96.7% (29/30)** rule correctness on 30 frozen held-out test questions vs **70.0% (21/30)** for single-shot Naive RAG (**+26.7 pp**, local `qwen3-8b-8k`, 0 runtime errors) |
| **Deterministic Calculation & Grounding** | **100.0% (6/6)** calculation numeric & grounded Python tool accuracy vs **33.3% (2/6)** for Naive RAG; **0.0%** unsupported numeric claim warnings |
| **Eval-Driven Closed Loop (`v1 → v2`)** | 4 general fixes diagnosed from v1 lifted cross-doc comparison **33.3% → 100.0%**, cut false refusals **20.8% → 4.2%**, raised open-ended LLM-Judge pass rate **41.7% → 58.3%**, and cut mean latency **-26%** (`33.9s → 25.1s`) — [Full v1 vs v2 Diff](eval/reports/V1_VS_V2_COMPARISON.md) |
| **Adaptive Fast/Deep Routing (`D`)** | Zero-LLM query triage + deterministic **Fast Gate** with automatic escalation into reflection/retries (`AGENT_ADAPTIVE_ROUTING=true`): cuts LLM calls **-38.8%** (`139 → 85`) & **-38.2%** (`136 → 84`), cuts cloud median latency **-42.2%** (`18.59s → 10.75s`) & API cost **-24.8%** (`\$3.79 → \$2.85 / 1k q`), holds **100%** cloud refusal / **0%** false refusal / **96.7%** local rule accuracy, and lifts open-ended LLM-Judge pass rate to **66.7%** on **both** Cloud & Local — [Cloud 4-Way](eval/reports/cloud_deepseek_4way/BENCHMARK_REPORT.md) · [Local 4-Way](eval/reports/local_qwen3_4way/BENCHMARK_REPORT.md) |
| **Stage-2 Cross-Encoder Reranker (`RRF+CE`)** | Local ONNX `jinaai/jina-reranker-v1-turbo-en` (150 MB, zero PyTorch/API keys) with **3-signal RRF+CE Rank Fusion (`w=0.4`)** designed after diagnosing prose-over-table regression in pure CE (`w=1.0`): on 40 frozen `test` questions lifts **Hit@1 `70.0% → 75.0%`**, **Hit@6 `90.0% → 95.0%`**, **MRR@6 `79.4% → 82.8%`**, **Recall@6 `88.8% → 92.5%`** (0 recall regressions); end-to-end on Cloud `B` lifts rule accuracy **`86.7% → 93.3%`** (+6.7 pp) & calc/refusal to **100%** at **\$1.34 / 1k q** (`+1.61s`) — [Retrieval Ablation](eval/reports/RERANKER_ABLATION.md) · [E2E Diff](eval/reports/RERANKER_E2E_COMPARISON.md) |
| **Cloud API & FinOps Verified** | Cross-model benchmark on cloud **`deepseek-v4.1-flash`** (150 live runs, 0 errors): **100%** refusal accuracy, **74–76%** citation precision, **4.50/5** open-ended faithfulness at **\$1.34 / 1k q** (`B+Reranker`), **\$2.85 / 1k q** (Adaptive `D`), or **\$3.79 / 1k q** (Full `C`) — [Local vs Cloud Report](eval/reports/LOCAL_VS_CLOUD_COMPARISON.md) |
| **Engineering & Release Readiness** | **140 automated tests** (`134` default backend pytest + `6` Vitest + `2` opt-in live-LLM tests), **60** PDF-verified benchmark questions (`137` verbatim quotes), multi-stage Docker/Nginx Compose, and GitHub Actions CI |

> **Why I built it this way:** Instead of relying on an unverified chatbot wrapper, probabilistic LLM steps are bounded inside deterministic code guardrails — table-row reconstruction for PDF financial statements, Python-only arithmetic with 3-layer verification (value presence, printed currency, stated-% consistency), non-overridable temporal reflection checks, and a frozen benchmark suite that proves every engineering trade-off with reproducible data.

---

## 1. Live Demo & Product Screenshots

**22-second walkthrough (real HSBC 372-page FY2025 Annual Report + local `qwen3-8b-8k`):** watch the agent stream live SSE nodes, catch and reject an ungrounded Round-1 calculation (`+20.36%` on p.233), trigger a conditional retry, compute the verified **`+5.89%`** Note 5 result in Python, and deep-link citation `[E8]` straight to **Page 296**.

![Live S5 Self-Correction Demo](docs/screenshots/demo-s5-retry.gif)

| Document Management & Indexing | Grounded Calculation & Live SSE Agent Trace | Multi-Round Retry, Verification & Page-296 Source |
|---|---|---|
| ![Document Upload & Indexing](docs/screenshots/01-documents.png) | ![Answer and Agent Trace](docs/screenshots/02-answer-calculation.png) | ![Retry Answer and Sources](docs/screenshots/03-citation-sources.png) |

---

## 2. Key Features

- **Auditable PDF Ingestion & Table Repair:** Drag-and-drop upload with strict extension/MIME/size/`%PDF-` magic-byte validation and SHA-256 deduplication; PyMuPDF per-page extraction with table-row reconstruction (`Profit before tax | 29,907 | 32,309`) and column-header preservation across chunk splits; clear errors for scanned, encrypted, or corrupt PDFs.
- **Hybrid Document Retrieval + Optional ONNX Cross-Encoder Reranker:** SQLite FTS5 lexical search fused with local `fastembed` (`BAAI/bge-small-en-v1.5`, ONNX) cosine similarity via Reciprocal Rank Fusion (`k=60`), plus an opt-in Stage-2 local ONNX Cross-Encoder (`RERANKER_PROVIDER=fastembed`, `jinaai/jina-reranker-v1-turbo-en`) using **3-signal RRF+CE rank fusion (`w=0.4`)** to lift top-rank precision and recall without demoting financial tables behind narrative prose.
- **Stateful LangGraph Research Agent + Optional Adaptive Routing:** Explicit 7-node `analyze → plan → retrieve → (calculate) → reflect → (refine & retry ≤2) → final_answer` workflow by default, plus an opt-in 9-node **Adaptive Routing** mode (`AGENT_ADAPTIVE_ROUTING=true`) that adds zero-LLM query triage (`route_query`), deterministic `fast_plan`, and a **Fast Gate** that short-circuits clean single-doc lookups (1 LLM call) and grounded calculations (2 LLM calls) while automatically escalating any ungrounded calculation or coverage gap into full reflection and retries.
- **Deterministic Tool Calling + 3-Layer Grounding:** The LLM invokes `yoy_growth`, `percent_change`, or `ratio` schemas; Python executes all arithmetic and validates unit/scale/currency/zero-denominator rules, **numeric presence in cited text**, **printed currency alignment**, and **stated-% narrative consistency** (`app/tools/consistency.py`).
- **Page-Anchored Citations & Honest Refusals:** Every `[E#]` marker resolves to exact document, page number, verbatim snippet, and `#page=N` PDF link; invalid citations are stripped; empty evidence or deterministic reflection gaps (such as missing target years) cannot be overridden by the LLM.
- **Live SSE Streaming UI & No-Key Mode:** Streams per-node execution events to a live Agent Trace timeline alongside structured calculation tables and an interactive Sources inspector. Defaults to a zero-credential `extractive` mode for instant offline demos.

---

## 3. System Architecture

```mermaid
flowchart LR
  subgraph Client["Browser (React 19 + TypeScript)"]
    UI["Dashboard · Live Trace · Sources"]
  end
  subgraph Edge["Frontend Container (Nginx)"]
    NGX["Static SPA + /api/* Reverse Proxy (SSE unbuffered)"]
  end
  subgraph Backend["FastAPI Container (Python 3.11)"]
    API["REST + SSE API"]
    ING["Ingestion: PyMuPDF + Table Repair + Page Chunks"]
    RET["HybridRetriever: FTS5 BM25 + bge-small-en-v1.5 RRF"]
    AG["LangGraph Financial Research Agent"]
    CALC["Deterministic Python Calculators + Grounding"]
  end
  VOL[("Persistent Volume /app/data\nSQLite · Uploads · ONNX Cache")]
  LLM["OpenAI-Compatible LLM\n(OpenAI · Gemini · DeepSeek · Ollama)"]

  UI --> NGX --> API
  API --> ING --> VOL
  API --> AG
  AG --> RET --> VOL
  AG --> CALC
  AG --> LLM
```

Detailed module boundaries, state reducers, security/cost controls, and design trade-offs are documented in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 4. LangGraph Workflow

```mermaid
stateDiagram-v2
  [*] --> analyze_question: A (intent, entities, years, calc?)
  analyze_question --> plan_research: B (1-5 scoped search tasks)
  plan_research --> retrieve_evidence: C (hybrid RRF search)
  retrieve_evidence --> calculate: needs_calculation
  retrieve_evidence --> reflect: otherwise
  calculate --> reflect: D (tool calls + 3-layer grounding)
  reflect --> final_answer: sufficient OR retry_count >= 2
  reflect --> refine_queries: insufficient AND retries left
  refine_queries --> retrieve_evidence: F (new / synonym queries)
  refine_queries --> final_answer: nothing new to search
  final_answer --> [*]: G (citation & numeric validation)
```

All transitions out of `retrieve_evidence`, `reflect`, and `refine_queries` are native LangGraph conditional edges (`add_conditional_edges`) rather than imperative loops, verified by `tests/test_agent_graph.py::test_graph_structure_has_conditional_edges`.

> **Optional Adaptive Routing (`AGENT_ADAPTIVE_ROUTING=true`):** Compiles a 9-node variant adding `route_query → fast_plan` ahead of retrieval plus deterministic **Fast Gate** conditional edges out of `retrieve_evidence` and `calculate`. Clean single-doc factual lookups skip `analyze`/`plan`/`reflect` (1 LLM call), grounded single-doc calculations skip `reflect` (2 LLM calls), while multi-document comparisons, unknown companies, future realised years, quarters, qualitative queries, or any ungrounded calculation automatically enter or escalate into `reflect → refine_queries → retry` (verified live on `FIN-FC-09` where round-1 ungrounded `ratio` auto-escalated and recovered to `50.96%` grounded). See [ARCHITECTURE.md](ARCHITECTURE.md) for the full 9-node diagram.

---

## 5. Real Case Study: Calculation Failure, Verification, Retry & Recovery

A real end-to-end failure observed on the **372-page HSBC Holdings plc Annual Report and Accounts 2025** (`qwen3-8b-8k`, Scenario S5) demonstrates why deterministic verification and bounded retries matter more than prompt engineering alone:

> **Question:** *"How much did HSBC spend on staff pay in 2025 compared with 2024, in percentage terms?"*

1. **Initial Failure (Before Verification — archived in [docs/eval/run1_before_consistency_check.md](docs/eval/run1_before_consistency_check.md)):**
   - Round 1 retrieved **p.233** (UK CEO pay-ratio narrative showing median UK employee pay in **£**: `£69,207` total pay vs `£57,500` salary — *both 2025 columns*).
   - The 8B LLM misread those two columns as 2025 vs 2024 group staff pay in `USD m` and reported **`+20.36%`**, ignoring `"69,207, a 3.8% increase compared with 2024"` printed right next to the number.
2. **Deterministic Verification Rejection (After Adding Currency & Consistency Checks):**
   - `currencies_in_text()` flagged the `USD` vs `£` mismatch, and `app/tools/consistency.py` detected that `+20.36%` contradicted the printed `3.8%` change adjacent to `69,207` on p.233.
   - Node D marked the calculation **`grounded=False`** and suppressed it from the answer; Node E (`reflect`) enforced a non-overridable gap (`required calculation has no successful, evidence-grounded result`).
3. **Conditional Retry & Recovery (Recorded in [docs/eval/real_model_results.md](docs/eval/real_model_results.md) & [03-citation-sources.png](docs/screenshots/03-citation-sources.png)):**
   - Node F (`refine_queries`) expanded `"staff pay"` to `"employee compensation and benefits 2024 2025"` and looped back to Node C.
   - Round 2 retrieved **Note 5 (p.296)**: `Employee compensation and benefits | 19,553 | 18,465 | 18,220` (`$m`).
   - Python computed **`(19,553 - 18,465) / 18,465 × 100 = +5.89%`** (`grounded=True`), cited `[E8] p.296`, and completed in 2 rounds (1 retry, 7 LLM calls).

---

## 6. Technology Stack

- **Backend:** Python 3.11, FastAPI, Pydantic v2, LangGraph 1.x, `langchain-openai`, PyMuPDF (`fitz`), `fastembed` (ONNX `BAAI/bge-small-en-v1.5`), SQLite (FTS5), NumPy
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS v4, `react-markdown`, `lucide-react`
- **LLM Support:** Any OpenAI-compatible Chat Completions endpoint with tool calling (OpenAI, Gemini OpenAI endpoint, DeepSeek, Ollama, vLLM) + zero-key `extractive` mode
- **Container & CI:** Multi-stage Dockerfiles (`python:3.11-slim` + `node:22-alpine` / `nginx:1.27-alpine`), Docker Compose v2, GitHub Actions CI (`ruff`, `pytest`, `oxlint`, `tsc`, `vitest`, Compose smoke & persistence tests)

---

## 7. Quick Start with Docker

Full container, host-Ollama networking (Windows/macOS/Linux), and cloud deployment instructions are in [DEPLOYMENT.md](DEPLOYMENT.md).

```bash
git clone <repository-url> financial-research-copilot
cd financial-research-copilot

# 1) Configure environment (defaults to zero-key extractive mode)
cp .env.example .env

# 2) Build and start backend + Nginx frontend containers
docker compose up --build -d
docker compose ps

# Open http://localhost:8080 (Nginx proxies /api/* and SSE to backend:8000)

# 3) Stop containers while keeping SQLite, PDFs & cached ONNX weights in volume `copilot_data`
docker compose down
```

> **Verification note:** Because Docker Engine was not installed on the local Windows build host, `docker compose up --build` was not executed locally. All Dockerfiles, `nginx.conf`, and `compose.yaml` are covered by automated config validation tests (`backend/tests/test_release_config.py`) and an end-to-end Ubuntu container build, smoke, and volume-persistence job in [.github/workflows/ci.yml](.github/workflows/ci.yml).

---

## 8. Local Development Setup

Prerequisites: Python 3.11+, Node.js 20+, Git. Optional: [Ollama](https://ollama.com) for a free local LLM.

```bash
# 1) Backend
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.lock        # cross-platform exact lock (or requirements-dev.txt)
cp ../.env.example .env                 # defaults to no-LLM extractive mode
uvicorn app.main:app --host 127.0.0.1 --port 8000

# 2) Frontend (new terminal)
cd frontend
npm ci
npm run dev                             # http://127.0.0.1:5173 (proxies /api to :8000)

# 3) Download official sample reports (repo root)
python scripts/download_samples.py      # HSBC 2025 reports + Standard Chartered FY2025
```

### Configuring an LLM (`backend/.env` or root `.env`)

```ini
# Hosted OpenAI-compatible API
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=sk-...

# Or free & local via Ollama + Qwen3-8B (used for all real-model tests; ~6 GB VRAM)
#   ollama pull qwen3:8b && ollama create qwen3-8b-8k -f ollama/Modelfile.qwen3-8b-8k
LLM_PROVIDER=openai
LLM_MODEL=qwen3-8b-8k
LLM_BASE_URL=http://localhost:11434/v1
LLM_REASONING_EFFORT=none
```

### Key API Endpoints (Interactive Docs: `/docs`)

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service health + active LLM / embedding providers |
| `POST` / `GET` / `DELETE` | `/api/documents` (`/{id}`) | Upload, list, inspect, delete uploaded PDFs |
| `PATCH` / `POST` | `/api/documents/{id}` (`.../reindex`) | Override company/year metadata or re-index |
| `GET` | `/api/documents/{id}/file` | Serve original PDF inline (`#page=N` deep links) |
| `POST` | `/api/search` | Raw hybrid BM25 + dense RRF retrieval |
| `POST` | `/api/agent/ask` · `/api/agent/stream` | Execute LangGraph agent (JSON or Server-Sent Events) |

---

## 9. Testing & Controlled RAG Benchmark (A vs B vs C vs D)

### Automated Test Suite

```bash
# Backend (134 default tests + Ruff lint; excludes paid/live_llm tests)
cd backend
ruff check app tests scripts ../eval
pytest -q -m "not live_llm"

# Optional real-LLM pytest (2 tests against live LLM + real HSBC PDF)
RUN_LIVE_LLM=1 pytest -m live_llm -s

# Frontend (oxlint, TypeScript, 6 Vitest tests, Vite production build)
cd ../frontend
npx oxlint && npm run typecheck && npm test && npm run build

# Verify all 60 benchmark questions & 137 verbatim quotes against official PDFs
cd ..
python eval/verify_dataset.py
```

### Reproducible AI Evaluation (`eval/`)

We evaluated four controlled configurations over the exact same frozen SQLite corpus (`1200/200` chunks), hybrid retriever (`top_k=6`), LLM (`temperature=0`), calculators, and citation post-processing across a verified 60-question benchmark (`12 dev` / `48 test` across 5 categories; **137 verbatim PDF quotes**, **15 Python-verified formulas**, **10 absence checks**):

- **A (`naive_rag`)**: Single hybrid retrieval → single LLM synthesis (no planning, tools, reflection, or retries)
- **B (`rag_tools`)**: Single hybrid retrieval → deterministic Python tools + 3-layer grounding → final answer
- **C (`full_agent`)**: Full 7-node LangGraph agent (planning, per-document scoping, tools, reflection, bounded retries ≤2)
- **D (`adaptive_agent`)**: 9-node Adaptive-Routed LangGraph agent (zero-LLM triage + deterministic `fast_plan` + Fast Gate with automatic escalation to `reflect` & bounded retries)

#### Held-Out Live Test Split Results — Local 8B 4-Way (`live_qwen3_4way_test30`, n = 30 stratified questions × 4 systems = 120 live LLM runs, 0 errors/timeouts)

Following v1 error analysis ([eval/reports/v1/BENCHMARK_REPORT.md](eval/reports/v1/BENCHMARK_REPORT.md)), we applied four general domain fixes (v2) and then added **Adaptive Routing (`D`)** on the exact same 30 frozen `test` questions.

Exact deterministic metrics, rule-based metrics, optional LLM-judge scores, and latency/token costs are kept **strictly separate** (full tables & raw JSONL: [Local 4-Way Report](eval/reports/local_qwen3_4way/BENCHMARK_REPORT.md), [Cloud 4-Way Report](eval/reports/cloud_deepseek_4way/BENCHMARK_REPORT.md), [v1 vs v2 Diff](eval/reports/V1_VS_V2_COMPARISON.md), and [ANALYSIS.md](eval/reports/ANALYSIS.md)):

| Metric Group | Metric (`test` stratified n=30 / system, Local `qwen3-8b-8k`) | A: Naive RAG | B: RAG + Tools | C: Full Agent | D: Adaptive Agent |
|---|---|---:|---:|---:|---:|
| **Exact** | Calculation Answer Numeric Accuracy | 33.3% (2/6) | 83.3% (5/6) | **100.0% (6/6)** | **100.0% (6/6)** |
| **Exact** | Grounded Python Tool Calculation Accuracy | 0.0% (0/6) | 66.7% (4/6) | **100.0% (6/6)** | **100.0% (6/6)** |
| **Exact** | All Numeric Items Accuracy (FE + FC) | 66.7% (8/12) | 91.7% (11/12) | **100.0% (12/12)** | **100.0% (12/12)** |
| **Exact** | Correct Refusal Rate (`insufficient_evidence`) | 50.0% (3/6) | **83.3% (5/6)** | **83.3% (5/6)** | **83.3% (5/6)** |
| **Exact** | False Refusal Rate *(lower is better)* | **0.0% (0/24)** | 20.8% (5/24) | 4.2% (1/24) | 4.2% (1/24) |
| **Exact** | Citation Page Hit / Precision | 87.5% / 55.6% | 91.7% / 60.8% | 91.7% / 61.6% | **95.8% / 61.9%** |
| **Exact** | Dual-Document Comparison Citation Rate | 83.3% (5/6) | 66.7% (4/6) | **100.0% (6/6)** | **100.0% (6/6)** |
| **Exact** | Unsupported Numeric Claim Rate *(lower is better)* | 25.0% (6/24) | 16.7% (4/24) | **0.0% (0/24)** | 4.2% (1/24) |
| **Retrieval** | Evidence Recall@K / Any-Page Hit Rate | 89.6% / 91.7% | 89.6% / 91.7% | **95.8% / 100.0%** | 93.8% / **100.0%** |
| **Rule-based** | Overall Category-Aware Rule Correctness (95% CI) | 70.0% (52–83%) | 83.3% (66–93%) | **96.7% (83–99%)** | **96.7% (83–99%)** |
| **LLM Judge*** | Open-Ended Pass Rate (`CM`+`RQ`, n=12, `qwen3-8b-8k`) | 33.3% (F 3.33) | 41.7% (F 3.33) | 58.3% (F 3.58) | **66.7% (F 3.75)** |
| **System** | Mean LLM Calls / Total LLM Calls | **1.00 / 30** | 1.20 / 36 | 4.53 / 136 | **2.80 / 84 (-38.2%)** |
| **System** | Mean Tokens / Total Tokens | **3,105 / 93k** | 4,002 / 120k | 10,178 / 305k | **8,349 / 250k (-18.0%)** |
| **System** | Adaptive Route Split (`fast / escalated / deep`) | — | — | — | `12 / 9 / 9` |

*\*Local 8B LLM-judge scores are exploratory only (subject to model bias, never treated as ground truth). On the standalone local `D` pass, Q1–Q15 averaged `18.18s` (single-call factual lookups `8.4–11.0s`), while Q16–Q30 experienced laptop GPU thermal throttling (`34.08s` mean, lifting overall local wall-clock mean to `26.13s` despite `-38.2%` fewer LLM calls and `-18.0%` fewer tokens); see the non-throttled Cloud API latency below.*

##### Evaluation-Driven Iteration: Full LangGraph Agent (`C`) Before (v1) → After (v2)

| Metric (`C: full_agent`, n=30 held-out test) | v1 Baseline | v2 Post-Fix | Change |
|---|---:|---:|---:|
| Overall Rule Correctness | 83.3% (25/30) | **96.7% (29/30)** | **+13.3 pp** |
| Cross-Document Comparison Rule Correctness | 33.3% (2/6) | **100.0% (6/6)** | **+66.7 pp** |
| False Refusal Rate *(lower is better)* | 20.8% (5/24) | **4.2% (1/24)** | **-16.7 pp** |
| Unsupported Numeric Claim Rate *(lower is better)* | 25.0% (6/24) | **0.0% (0/24)** | **-25.0 pp** |
| Optional LLM Judge Pass Rate (`CM`+`RQ`) | 41.7% | **58.3%** | **+16.7 pp** |
| Mean Latency / Tokens per Question | 33.93s / 11,847 | **25.05s / 10,178** | **-8.89s / -14%** |

##### Cloud API 4-Way & FinOps Comparison: `deepseek-v4.1-flash` vs Local 8B (`test30`, 120 cloud + 120 local live runs, 0 errors)

Full 4-way cloud tables & charts: [eval/reports/cloud_deepseek_4way/BENCHMARK_REPORT.md](eval/reports/cloud_deepseek_4way/BENCHMARK_REPORT.md) · Local vs Cloud 3-way diff: [eval/reports/LOCAL_VS_CLOUD_COMPARISON.md](eval/reports/LOCAL_VS_CLOUD_COMPARISON.md) *(API cost computed at DeepSeek peak list rates `$0.30/1M in`, `$1.20/1M out`; off-peak is 50% lower)*.

| Configuration & Model (n=30, 0 errors) | Rule Correct | Calc / Refusal | False Refusal | Cite Hit / Prec | Judge Pass (F / G) | Mean / p50 Latency | Calls / Tokens | Est. API Cost (30q / 1k q) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: Naive RAG** (`deepseek-v4.1-flash`) | 70.0% (21/30) | 33.3% / 83.3% | **0.0%** | 91.7% / 70.8% | 58.3% (4.08 / 3.92) | **4.90s / 4.65s** | 30 / 85k | \$0.0309 (**\$1.03 / 1k**) |
| **B: RAG + Tools** (`deepseek-v4.1-flash`) | 86.7% (26/30) | 83.3% / 83.3% | **0.0%** | 91.7% / 70.5% | **66.7%** (**4.50** / 4.17) | 5.81s / 5.10s | 36 / 113k | \$0.0409 (**\$1.36 / 1k**) |
| **C: Full Agent** (`deepseek-v4.1-flash`) | 93.3% (28/30) | **100.0% / 100.0%** | 8.3% | **95.8% / 76.0%** | 50.0% (**4.50** / 3.75) | 19.56s / 18.59s | 139 / 319k | \$0.1136 (**\$3.79 / 1k**) |
| **D: Adaptive Agent** (`deepseek-v4.1-flash`) | 86.7% (26/30) | 83.3% / **100.0%** | **0.0%** | **95.8%** / 75.0% | **66.7%** (**4.50 / 4.25**) | **14.37s / 10.75s** | **85 / 243k** | **\$0.0854 (\$2.85 / 1k)** |
| **D: Adaptive Agent** (Local `qwen3-8b-8k`) | **96.7% (29/30)** | **100.0%** / 83.3% | 4.2% | **95.8%** / 61.9% | **66.7%** (3.75 / 3.50) | 26.13s* / 25.70s* | **84 / 250k** | **\$0.00 (local on-prem)** |

| Cloud 4-Way Exact Quality, Grounding & Safety (A vs B vs C vs D) | Cloud 4-Way Latency & LLM Call Overhead (A vs B vs C vs D) |
|---|---|
| ![Cloud 4-Way Exact Quality Metrics](eval/reports/cloud_deepseek_4way/charts/exact_quality_metrics.svg) | ![Cloud 4-Way Latency and Calls](eval/reports/cloud_deepseek_4way/charts/latency_and_calls.svg) |

##### Stage-2 Cross-Encoder Reranker Ablation (Held-Out `test` Retrieval n=40 & Cloud E2E n=30)

Diagnosed on `dev` (`n=10`) and evaluated untouched on all **40 held-out `test` answerable questions** ([RERANKER_ABLATION.md](eval/reports/RERANKER_ABLATION.md)) plus end-to-end Cloud `B: rag_tools` ([RERANKER_E2E_COMPARISON.md](eval/reports/RERANKER_E2E_COMPARISON.md)):

| Retrieval Variant (`test` n=40, `jina-reranker-v1-turbo-en`, top-24 → top-6) | Hit@1 | Hit@3 | Hit@6 | MRR@6 | Recall@6 | Latency (Mean / p50) |
|---|---:|---:|---:|---:|---:|---:|
| **Stage-1: Hybrid RRF** (`BM25 + bge-small`) | 70.0% | 87.5% | 90.0% | 79.4% | 88.8% | **39 ms / 34 ms** |
| **Stage-2a: Pure Cross-Encoder (`w=1.0`)** *(prose-over-table bias)* | 47.5% | 82.5% | **95.0%** | 65.0% | **92.5%** | 2,143 ms / 2,251 ms |
| **Stage-2b: RRF + Cross-Encoder Fusion (`w=0.4`)** | **75.0% (+5.0)** | **90.0% (+2.5)** | **95.0% (+5.0)** | **82.8% (+3.4)** | **92.5% (+3.8)** | 2,296 ms / 2,391 ms |

![Cross-Encoder Retrieval Ablation](eval/reports/charts/reranker_ablation.svg)

* **End-to-End Cloud Verification (`B: rag_tools` → `B + RRF+CE Reranker`, `deepseek-v4.1-flash`, n=30, 0 errors):** Lifts single-shot rule correctness **`86.7% → 93.3%` (+6.7 pp)**, calculation numeric accuracy **`83.3% → 100.0%`**, correct refusal **`83.3% → 100.0%`**, qualitative risk **`83.3% → 100.0%`** (solving `FIN-RQ-05` single-shot), and citation precision **`70.5% → 73.6%`** (+3.1 pp) at **`+1.61s`** mean latency (`5.81s → 7.42s`) and **\$0 extra API cost** (`\$1.34 / 1k q`). Because CPU ONNX reranking adds ~2.2s per search call, `RERANKER_PROVIDER` defaults to `none` and is opt-in when higher single-round precision is desired (or on GPU).

**Key Takeaways:**
1. **Structural Wins Over Naive RAG:** Across **both** local 8B and cloud DeepSeek, single-shot Naive RAG stays stuck at **33.3%** calculation accuracy (`70.0%` rule), proving deterministic Python tools and stateful verification are structural wins rather than small-model artifacts.
2. **Adaptive Routing FinOps Pareto Frontier (`D` vs `C`):** On cloud `deepseek-v4.1-flash`, Adaptive Routing (`fast=13, fast_escalated=8, deep=9`) cuts **median latency by -42.2%** (`18.59s → 10.75s`), **mean latency by -26.5%** (`19.56s → 14.37s`), **LLM calls by -38.8%** (`139 → 85`), **tokens by -23.9%**, and **API cost by -24.8%** (`\$3.79 → \$2.85 / 1k queries`; factual lookups run in **1 call / 5.05s**, -69% latency) while keeping **100.0%** refusal accuracy, **0.0%** false refusals, **0.0%** unsupported numeric claims, **95.8%** citation page hit, highest **Evidence Recall@K (95.83%)**, and highest open-ended Judge **Pass Rate (66.7%) & Groundedness (4.25/5)**. On local `qwen3-8b-8k`, **D** matches **C**'s **96.7% (29/30)** rule correctness & **100% (6/6)** calculation accuracy (including live Fast-Path auto-escalation recovery on `FIN-FC-09`) with **-38.2%** fewer LLM calls and **-18.0%** fewer tokens.
3. **Honest Trade-Offs:** On cloud `D`, rule correctness was `86.7%` vs `C`'s `93.3%` due to (a) `FIN-FC-07` where both C and D ran the identical grounded tool (`yoy_growth = -10.24%` on accounting-parenthesis negative expenses `$(36,428)m` vs `$(33,043)m`) and D flagged the sign artifact in `Limitations` while quoting the report's rounded `10%` in prose, (b) `FIN-RQ-05` where deterministic `fast_plan` had narrower initial coverage than C's LLM planner, and (c) +1/-1 cloud variance across deep-routed comparisons (`FIN-CM-06` upgraded, `FIN-CM-04` regressed). See [TEST_REPORT.md](TEST_REPORT.md) and [eval/README.md](eval/README.md) for reproduction commands.

---

## 10. Known Limitations

- **Text-based PDFs only:** Scanned / image-only PDFs are rejected with an explicit error (OCR is out of scope).
- **Complex multi-header tables:** `join_table_rows()` and column-header carry handle standard income statements and note tables well, but nested sub-header grids can still challenge smaller LLMs when no nearby narrative percentage triggers consistency checks.
- **Model, routing & retrieval trade-offs:** Local 8B averages `25.1s` with lower open-ended faithfulness (`3.58/5` vs `4.50/5` on cloud `deepseek-v4.1-flash`) and experiences laptop GPU thermal throttling on back-to-back local benchmark runs. Enabling `AGENT_ADAPTIVE_ROUTING=true` (`D`) cuts cloud median latency by **-42.2%** (`18.59s → 10.75s`) and API cost by **-24.8%** (`\$3.79 → \$2.85 / 1k q`), though dense multi-item qualitative queries (`FIN-RQ-05`) and accounting-negative expense signs (`FIN-FC-07`) still benefit from full deep planning or sign-aware expense normalization. Remote OpenAI embedding endpoints remain unverified locally.
- **Single-user MVP scope:** No authentication, multi-tenancy, FX conversion, or multi-turn conversation memory (tracked in [ROADMAP.md](ROADMAP.md)).

---

## 11. Open-Source Attribution & Licensing

- **Reference design patterns:** Adapted (re-implemented, no files copied verbatim) from [google-gemini/gemini-fullstack-langgraph-quickstart](https://github.com/google-gemini/gemini-fullstack-langgraph-quickstart) (Apache License 2.0, commit `e34e569`).
- **Local verification model:** [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (Apache License 2.0) served locally via Ollama.
- **Sample annual reports:** Public investor-relations PDFs from HSBC Holdings plc and Standard Chartered PLC are downloaded on demand via `scripts/download_samples.py` and are **not** redistributed in this repository (see [samples/SOURCES.md](samples/SOURCES.md)).
- **PyMuPDF AGPL-3.0 Notice:** This project uses **PyMuPDF** for PDF extraction, which is licensed under **AGPL-3.0** (or an Artifex commercial license). While appropriate for an open-source portfolio project, any closed-source or proprietary hosted deployment must either comply with AGPL-3.0 network-source disclosure, purchase a commercial PyMuPDF license, or swap the PDF backend (e.g. `pypdf` / `pdfplumber`). Full dependency notices are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
