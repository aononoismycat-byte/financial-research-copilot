# Financial Research Copilot

**AI-powered financial document research agent.** Upload company annual reports (PDF), ask questions in
natural language, and get answers that are grounded in the reports — with page-level citations,
deterministic calculations and an explicit "cannot confirm" when the evidence is not there.

Built with **LangGraph · FastAPI · React/TypeScript · SQLite FTS5 + local embeddings · PyMuPDF**.

> Status: complete second-stage MVP. Verified end-to-end with real public reports (HSBC 2025,
> Standard Chartered FY2025) and a real local LLM (Qwen3-8B via Ollama). See [TEST_REPORT.md](TEST_REPORT.md)
> for exactly what was and was not verified.

## What it actually does

| Capability | Implementation |
|---|---|
| Upload & manage reports | Drag-and-drop upload, validation (type, size, magic bytes, dedupe), background indexing with live status, per-document selection, delete / re-index, open original PDF. |
| PDF processing | PyMuPDF per-page extraction, table-row reconstruction (`Profit before tax \| 29,907 \| 32,309`), page-anchored chunks, clear errors for scanned / encrypted / corrupt PDFs (no OCR). |
| Retrieval | Hybrid BM25 (SQLite FTS5) + dense (`bge-small-en-v1.5`, local ONNX) with Reciprocal Rank Fusion; scoped per document for comparisons. |
| LangGraph agent | 7 nodes: analyze → plan → retrieve → (calculate) → reflect → (refine & retry ≤2) → answer, with real conditional edges and accumulated state. |
| Tool calling | The LLM calls `yoy_growth` / `percent_change` / `ratio`; Python does the math, validates units/periods/zero-denominators, and verifies inputs against the cited passage (value presence, printed currency, and stated-% consistency). |
| Grounded answers | `[E#]` citations → document, page, verbatim snippet, link to the PDF page. Invalid citations are removed; numbers not found in evidence/tool output are flagged. |
| Honest refusals | No evidence ⇒ refusal without calling the LLM; reflection gaps (e.g. requested year absent) cannot be overridden by the model. |
| Streaming UI | SSE stream of node events → live "Agent trace" timeline; answer card with status, calculation table, warnings; sources panel. |
| No-key mode | `LLM_PROVIDER=extractive`: full pipeline without any LLM, clearly labelled, returns verbatim passages only and never computes numbers. |

## Screenshots

| Answer, calculation table & live Agent trace (HSBC Strategic Report 2025) | Multi-round retry, calculation & page-296 source (HSBC Annual Report 2025) |
|---|---|
| ![Answer and Agent Trace](docs/screenshots/02-answer-calculation.png) | ![Retry Answer and Sources](docs/screenshots/03-citation-sources.png) |

## Architecture

```mermaid
flowchart LR
  UI["React dashboard"] -- "REST + SSE" --> API["FastAPI"]
  API --> ING["Ingestion (PyMuPDF)"] --> DB[("SQLite: chunks, FTS5, embeddings")]
  API --> AG["LangGraph agent"]
  AG --> RET["Hybrid retriever"] --> DB
  AG --> CALC["Python calculators"]
  AG --> LLM["OpenAI-compatible LLM"]
```

```mermaid
flowchart TD
  A[analyze_question] --> B[plan_research] --> C[retrieve_evidence]
  C -- needs calculation --> D[calculate: LLM tool calls → Python]
  C -- otherwise --> E[reflect]
  D --> E
  E -- sufficient / budget hit --> G[final_answer]
  E -- gaps & retries left --> F[refine_queries]
  F -- new queries --> C
  F -- nothing new --> G
```

Details, state schema and trade-offs: [ARCHITECTURE.md](ARCHITECTURE.md).

## Tech stack

* **Backend:** Python 3.11, FastAPI, Pydantic v2, LangGraph 1.x, langchain-openai, PyMuPDF, fastembed, SQLite (FTS5), NumPy
* **Frontend:** React 19, TypeScript, Vite, Tailwind CSS v4, react-markdown, lucide-react
* **LLM:** any OpenAI-compatible Chat Completions API with tool calling (OpenAI, Gemini OpenAI endpoint, DeepSeek, Ollama, vLLM)
* **Tests:** pytest (100 default tests incl. real-PDF tests + 2 opt-in `live_llm` tests), Vitest (6 frontend tests)

## Quick start

Prerequisites: Python 3.11+, Node.js 20+, Git. Optional: [Ollama](https://ollama.com) for a free local LLM.

```bash
git clone <this repo> financial-research-copilot && cd financial-research-copilot

# 1) Backend
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.lock        # exact tested versions (or requirements-dev.txt for ranges)
cp ../.env.example .env                 # then choose an LLM option inside (default: no-LLM extractive mode)
uvicorn app.main:app --host 127.0.0.1 --port 8000

# 2) Frontend (new terminal)
cd frontend
npm ci
npm run dev                             # http://127.0.0.1:5173 (proxies /api to :8000)

# 3) Sample reports (new terminal, repo root)
python scripts/download_samples.py      # HSBC 2025 reports + Standard Chartered FY2025 (official URLs)
```

Open http://127.0.0.1:5173, drop the PDFs into the upload zone, wait for **Indexed**, select reports and ask.
The first indexing downloads the embedding model (~130 MB) into `backend/data/models`.
Indexing time measured on a laptop CPU: 38-page report ≈ 30 s, 372-page report ≈ several minutes.

### Choosing an LLM

Edit `backend/.env` (template: [.env.example](.env.example)):

```ini
# OpenAI
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=sk-...

# or free & local: Ollama + Qwen3-8B (what the real-model tests used; needs ~6 GB VRAM)
#   ollama pull qwen3:8b && ollama create qwen3-8b-8k -f ollama/Modelfile.qwen3-8b-8k
LLM_PROVIDER=openai
LLM_MODEL=qwen3-8b-8k
LLM_BASE_URL=http://localhost:11434/v1
LLM_REASONING_EFFORT=none
```

Without any of these the app runs in **extractive mode** (no LLM): retrieval, routing and citations work, answers are verbatim passages, no calculations.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | status + configured providers |
| POST | `/api/documents` | multipart upload (`file`, optional `company`, `fiscal_year`) → indexing in background |
| GET | `/api/documents` · `/api/documents/{id}` | list / detail incl. status, pages, chunks, errors |
| PATCH | `/api/documents/{id}` | edit company / fiscal year |
| POST | `/api/documents/{id}/reindex` | re-parse and re-index |
| DELETE | `/api/documents/{id}` | delete file + index |
| GET | `/api/documents/{id}/file` | original PDF (inline, supports `#page=N`) |
| POST | `/api/search` | raw hybrid retrieval (debugging) |
| POST | `/api/agent/ask` | run the agent, JSON answer + trace |
| POST | `/api/agent/stream` | run the agent, Server-Sent Events (`start`, `node`, `final`, `error`, `done`) |

Interactive docs: http://127.0.0.1:8000/docs

## Example questions

* What was HSBC's reported profit before tax in 2025?
* How did HSBC's profit after tax change year over year from 2024 to 2025?
* What are the top and emerging risks highlighted in HSBC's 2025 annual report?
* Compare the liquidity risk discussions of HSBC and Standard Chartered.
* What was HSBC's net profit in 2012? *(expected: cannot be confirmed from the 2025 reports)*

Real outputs for these are in [docs/eval/real_model_results.md](docs/eval/real_model_results.md).

## Testing

```bash
cd backend
pytest -q                          # 100 default tests: calculators, consistency, PDF, retrieval/citations, graph routing, API e2e, real PDFs
pytest -m real_pdf -q              # only the tests on the downloaded HSBC / Standard Chartered PDFs
# real LLM (opt-in, uses LLM_* from .env or env vars; 2 tests):
RUN_LIVE_LLM=1 pytest -m live_llm -s
# acceptance scenarios against the running server (writes docs/eval/real_model_results.*):
python scripts/eval_scenarios.py

cd ../frontend
npm test && npm run build          # 6 Vitest tests + tsc -b + Vite bundle
```

LLM behaviour in the default suite is simulated with a **scripted mock chat model** (it exercises the real
LangChain tool-call parsing and the real graph); real-model results are reported separately. See [TEST_REPORT.md](TEST_REPORT.md).

## Project layout

```
backend/
  app/
    agent/        graph.py (LangGraph), state.py, schemas.py, models.py, prompts.py, citations.py, heuristics.py
    api/          routes_documents.py, routes_agent.py (SSE), schemas.py
    ingestion/    pdf_parser.py, chunker.py, pipeline.py
    retrieval/    embeddings.py, retriever.py
    storage/      db.py (SQLite + FTS5)
    tools/        financial.py (calculators), consistency.py (stated-% cross-check), calculator_tools.py (LLM tool schemas)
  scripts/        eval_scenarios.py, smoke_agent.py
  tests/
frontend/src/     App.tsx, components/, lib/ (api client, SSE parser)
ollama/           Modelfile for the local test model
samples/          SOURCES.md (PDFs downloaded by scripts/download_samples.py)
docs/eval/        recorded real-model outputs
```

## Known limitations

* Text-based PDFs only; scanned PDFs are rejected (no OCR).
* Table handling is heuristic: rows are re-joined, but column headers can be far from the numbers; the model
  must map columns to years (it can get this wrong on complex multi-header tables — the grounding check only
  proves the number exists in the cited passage, not that it belongs to the right column).
* Small local models (Qwen3-8B) are slower (≈30–120 s per question on an 8 GB laptop GPU) and weaker at
  multi-document synthesis than hosted frontier models. Hosted providers were not tested (no API key was available).
* Company / fiscal-year detection is regex-based; it can be corrected in the API (`PATCH`).
* No authentication or multi-tenancy (single-user local app by design). No conversation memory: each question is independent.
* No FX conversion: cross-currency calculations are refused.

Future work is tracked in [ROADMAP.md](ROADMAP.md). Third-party code and licenses: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
