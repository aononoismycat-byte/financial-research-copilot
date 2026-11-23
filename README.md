# Financial Research Copilot

**An auditable, LangGraph-orchestrated financial document research agent** that turns raw corporate annual reports (PDF) into page-cited analysis, deterministic Python financial calculations, and honest refusals when evidence is missing. Built with **LangGraph · FastAPI · React/TypeScript · SQLite FTS5 + local ONNX embeddings · PyMuPDF**, packaged for Docker/Nginx deployment with GitHub Actions CI and a reproducible 60-question A/B/C RAG benchmark.

---

## 1. Product Screenshots

| Document Management & Indexing | Grounded Calculation & Live SSE Agent Trace | Multi-Round Retry, Verification & Page-296 Source |
|---|---|---|
| ![Document Upload & Indexing](docs/screenshots/01-documents.png) | ![Answer and Agent Trace](docs/screenshots/02-answer-calculation.png) | ![Retry Answer and Sources](docs/screenshots/03-citation-sources.png) |

---

## 2. Key Features

- **Auditable PDF Ingestion & Table Repair:** Drag-and-drop upload with strict extension/MIME/size/`%PDF-` magic-byte validation and SHA-256 deduplication; PyMuPDF per-page extraction with table-row reconstruction (`Profit before tax | 29,907 | 32,309`) and column-header preservation across chunk splits; clear errors for scanned, encrypted, or corrupt PDFs.
- **Hybrid Document Retrieval (BM25 + Dense RRF):** SQLite FTS5 lexical search fused with local `fastembed` (`BAAI/bge-small-en-v1.5`, ONNX) cosine similarity via Reciprocal Rank Fusion (`k=60`), with per-document scoping for cross-bank comparisons.
- **Stateful 7-Node LangGraph Research Agent:** Explicit `analyze → plan → retrieve → (calculate) → reflect → (refine & retry ≤2) → final_answer` workflow using real LangGraph conditional edges, accumulated state reducers, and strict LLM-call/retry budgets.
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

## 9. Testing & Controlled RAG Benchmark (A vs B vs C)

### Automated Test Suite

```bash
# Backend (114 default tests + Ruff lint; excludes paid/live_llm tests)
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

We evaluated three controlled configurations over the exact same frozen SQLite corpus (`1200/200` chunks), hybrid retriever (`top_k=6`), LLM (`qwen3-8b-8k`, `temperature=0`), calculators, and citation post-processing across a verified 60-question benchmark (`12 dev` / `48 test` across 5 categories; **137 verbatim PDF quotes**, **15 Python-verified formulas**, **10 absence checks**):

- **A (`naive_rag`)**: Single hybrid retrieval → single LLM synthesis (no planning, tools, reflection, or retries)
- **B (`rag_tools`)**: Single hybrid retrieval → deterministic Python tools + 3-layer grounding → final answer
- **C (`full_agent`)**: Full 7-node LangGraph agent (planning, per-document scoping, tools, reflection, bounded retries ≤2)

#### Held-Out Live Test Split Results (`live_qwen3_test30`, n = 30 stratified questions — 6/category × 3 systems = 90 live LLM runs, 0 errors/timeouts)

Exact deterministic metrics, rule-based metrics, optional LLM-judge scores, and latency/token costs are kept **strictly separate** (full tables & raw JSONL: [eval/reports/BENCHMARK_REPORT.md](eval/reports/BENCHMARK_REPORT.md) and [eval/reports/ANALYSIS.md](eval/reports/ANALYSIS.md)):

| Metric Group | Metric | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent |
|---|---|---:|---:|---:|
| **Exact** | Calculation Answer Numeric Accuracy | 33.3% (2/6) | **100.0% (6/6)** | **100.0% (6/6)** |
| **Exact** | Grounded Python Tool Calculation Accuracy | 0.0% (0/6) | **100.0% (6/6)** | **100.0% (6/6)** |
| **Exact** | All Numeric Items Accuracy (FE + FC) | 66.7% (8/12) | **100.0% (12/12)** | **100.0% (12/12)** |
| **Exact** | Correct Refusal Rate (`insufficient_evidence`) | 50.0% (3/6) | 66.7% (4/6) | **83.3% (5/6)** |
| **Exact** | False Refusal Rate *(lower is better)* | **0.0% (0/24)** | 4.2% (1/24) | 20.8% (5/24) |
| **Exact** | Citation Page Hit Rate | 87.5% (21/24) | 87.5% (21/24) | **95.8% (23/24)** |
| **Exact** | Citation Page Precision (mean) | 58.0% | 58.7% | **70.4%** |
| **Retrieval** | Evidence Recall@K / Any-Page Hit Rate | 89.6% / 91.7% | 89.6% / 91.7% | **95.8% / 100.0%** |
| **Rule-based** | Overall Category-Aware Rule Correctness (95% CI) | 70.0% (52–83%) | 80.0% (63–90%) | **83.3% (66–93%)** |
| **LLM Judge*** | Open-Ended Pass Rate (`CM`+`RQ`, n=12, `qwen3-8b-8k`) | 41.7% (F 3.50) | 41.7% (F 3.50) | 41.7% (F 3.08) |
| **System** | Median / Mean / P90 Latency (s) | **11.3 / 13.3 / 20.5** | 14.1 / 14.2 / 21.9 | 26.4 / 33.9 / 64.3 |
| **System** | Mean LLM Calls / Mean Tokens per Question | **1.00 / 3,105** | 1.30 / 4,256 | 4.77 / 11,847 |

*\*Local 8B LLM-judge scores are exploratory only (subject to model bias, never treated as ground truth).*

| Exact Quality, Grounding & Safety | Latency & LLM Call Overhead |
|---|---|
| ![Exact Quality Metrics](eval/reports/charts/exact_quality_metrics.svg) | ![Latency and Calls](eval/reports/charts/latency_and_calls.svg) |

**Key Takeaways:** Adding deterministic Python tools (`A → B`) delivers a **+66.7 pp** exact calculation jump with minimal latency/token overhead (+1.06× mean latency). Adding full LangGraph planning, reflection, and retries (`B → C`) eliminates all retrieval misses (`100%` any-page hit), raises citation precision (`58.7% → 70.4%`), and improves out-of-scope refusal (`66.7% → 83.3%`), while revealing honest 8B trade-offs: **~2.5× latency**, **~3.8× tokens**, and **20.8% false refusals** caused by over-triggering calculations on already-reported ratio comparisons (`FIN-CM-03/05/08`) and occasional `DraftAnswer.status` mislabeling (`FIN-FC-05/09`). See [TEST_REPORT.md](TEST_REPORT.md) and [eval/README.md](eval/README.md) for reproduction commands.

---

## 10. Known Limitations

- **Text-based PDFs only:** Scanned / image-only PDFs are rejected with an explicit error (OCR is out of scope).
- **Complex multi-header tables:** `join_table_rows()` and column-header carry handle standard income statements and note tables well, but nested sub-header grids can still challenge smaller LLMs when no nearby narrative percentage triggers consistency checks.
- **Local 8B model trade-offs & unverified cloud APIs:** All live runs used local `qwen3-8b-8k` (Ollama) because no commercial API keys were configured. On 8B, `full_agent` occasionally over-triggers calculations on ratio comparisons (raising false refusals) and incurs 26–75 s latency; hosted frontier models (OpenAI/Gemini/Claude) were not tested live.
- **Post-processing nuance:** `unverified_numbers` currently flags formula constants like `100` (from `* 100` in prose explanations) when `100` is absent from the cited passage, accounting for most `unsupported_numeric_claim` warnings in B and C.
- **Single-user MVP scope:** No authentication, multi-tenancy, FX conversion, or multi-turn conversation memory (tracked in [ROADMAP.md](ROADMAP.md)).

---

## 11. Open-Source Attribution & Licensing

- **Reference design patterns:** Adapted (re-implemented, no files copied verbatim) from [google-gemini/gemini-fullstack-langgraph-quickstart](https://github.com/google-gemini/gemini-fullstack-langgraph-quickstart) (Apache License 2.0, commit `e34e569`).
- **Local verification model:** [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (Apache License 2.0) served locally via Ollama.
- **Sample annual reports:** Public investor-relations PDFs from HSBC Holdings plc and Standard Chartered PLC are downloaded on demand via `scripts/download_samples.py` and are **not** redistributed in this repository (see [samples/SOURCES.md](samples/SOURCES.md)).
- **PyMuPDF AGPL-3.0 Notice:** This project uses **PyMuPDF** for PDF extraction, which is licensed under **AGPL-3.0** (or an Artifex commercial license). While appropriate for an open-source portfolio project, any closed-source or proprietary hosted deployment must either comply with AGPL-3.0 network-source disclosure, purchase a commercial PyMuPDF license, or swap the PDF backend (e.g. `pypdf` / `pdfplumber`). Full dependency notices are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
