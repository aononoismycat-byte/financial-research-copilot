# Architecture — Financial Research Copilot

## 1. Overview

```mermaid
flowchart LR
  subgraph Browser["React + TypeScript (Vite, Tailwind)"]
    UP[Upload & document list]
    CHAT[Chat + answer cards]
    TR[Agent trace timeline]
    SRC[Sources / citations]
  end
  subgraph API["FastAPI (Python 3.11)"]
    DOCS["/api/documents"]
    SEARCH["/api/search"]
    ASK["/api/agent/ask (JSON)"]
    STREAM["/api/agent/stream (SSE)"]
  end
  subgraph Core
    ING["Ingestion: PyMuPDF -> table-row repair -> page-anchored chunks"]
    RET["HybridRetriever: SQLite FTS5 BM25 + dense cosine, fused with RRF"]
    AG["LangGraph ResearchAgent"]
    CALC["Deterministic calculators (Python)"]
  end
  DB[("SQLite: documents, chunks, FTS5, float32 embeddings")]
  FS[("data/uploads/*.pdf")]
  LLM["OpenAI-compatible LLM (OpenAI, Gemini, DeepSeek, Ollama...)"]
  EMB["fastembed bge-small-en-v1.5 (local ONNX)"]

  UP --> DOCS --> ING --> DB
  ING --> FS
  ING --> EMB
  CHAT --> STREAM --> AG
  AG --> RET --> DB
  AG --> CALC
  AG --> LLM
  STREAM -- "node events" --> TR
  STREAM -- "final answer + citations" --> SRC
```

Single process, single SQLite file, no external services required (an LLM endpoint is optional).

## 2. Backend modules

| Module | Responsibility |
|---|---|
| `app/config.py` | All settings (pydantic-settings, env / `.env`). |
| `app/storage/db.py` | SQLite schema + queries (documents, chunks, FTS5). Short-lived connections → thread-safe. |
| `app/ingestion/pdf_parser.py` | PyMuPDF extraction per page, text cleaning, **table-row reconstruction**, metadata detection, rejection of encrypted / image-only / corrupt PDFs. |
| `app/ingestion/chunker.py` | Page-anchored chunking (chunks never cross pages ⇒ citations map to exactly one page) with table column-header preservation when a table spans multiple chunks. |
| `app/ingestion/pipeline.py` | Upload validation (extension, MIME, size, `%PDF-` magic bytes, SHA-256 dedupe), background indexing, status tracking. |
| `app/retrieval/embeddings.py` | `fastembed` / `openai` / `hash` / `none` providers; crash-safe onnxruntime loading. |
| `app/retrieval/reranker.py` | Optional Stage-2 local ONNX Cross-Encoder reranker (`fastembed.rerank.cross_encoder`, default `jinaai/jina-reranker-v1-turbo-en`) with graceful fallback to Stage-1 RRF. |
| `app/retrieval/retriever.py` | Two-stage Hybrid Retrieval: Stage-1 BM25 + dense RRF (`k=60`) with optional Stage-2 Cross-Encoder 3-signal rank fusion (`reranker_fusion_weight=0.4`). |
| `app/tools/financial.py` | Deterministic `yoy_growth`, `percent_change`, `ratio`; unit parsing; numeric & currency grounding helpers. |
| `app/tools/consistency.py` | Cross-checks computed % changes against percentage changes printed next to the cited figure in the passage (catches mismatched table columns). |
| `app/tools/calculator_tools.py` | Tool schemas exposed to the LLM + validated dispatch. |
| `app/agent/*` | LangGraph state, nodes, adaptive routing, prompts, model back-ends (with token accounting & `json_schema` fallback), citation post-processing, and internal A/B/C/D evaluation wrappers (`baselines.py`). |
| `app/api/*` | REST + SSE endpoints and API schemas. |

## 3. LangGraph workflow

```mermaid
stateDiagram-v2
  [*] --> analyze_question: A
  analyze_question --> plan_research: B
  plan_research --> retrieve_evidence: C
  retrieve_evidence --> calculate: needs_calculation
  retrieve_evidence --> reflect: otherwise
  calculate --> reflect: D
  reflect --> final_answer: sufficient OR retry_count >= 2
  reflect --> refine_queries: insufficient AND retries left
  refine_queries --> retrieve_evidence: new queries
  refine_queries --> final_answer: nothing new to search
  final_answer --> [*]: G
```

All arrows leaving `retrieve_evidence`, `reflect` and `refine_queries` are real LangGraph
**conditional edges** (`add_conditional_edges`); the loop is executed by the LangGraph runtime,
not by a Python `while`. `tests/test_agent_graph.py::test_graph_structure_has_conditional_edges`
asserts this on the compiled graph.

### Optional Adaptive Routing Mode (`AGENT_ADAPTIVE_ROUTING=true`)

When enabled (default `false` for backward compatibility, evaluated as System **D: `adaptive_agent`**),
`ResearchAgent._build()` compiles a 9-node StateGraph adding zero-LLM triage (`route_query`),
deterministic planning (`fast_plan`), and **Fast Gate** conditional edges after retrieval and
calculation:

```mermaid
stateDiagram-v2
  [*] --> route_query: Zero-LLM triage (heuristics.classify_route)
  route_query --> fast_plan: single-doc clean query
  route_query --> analyze_question: multi-doc / comparison / unmatched company / future year / quarter
  fast_plan --> retrieve_evidence: deterministic queries (0 LLM calls)
  analyze_question --> plan_research
  plan_research --> retrieve_evidence
  retrieve_evidence --> calculate: needs_calculation
  retrieve_evidence --> final_answer: fast path + Fast Gate passed (1 LLM call)
  retrieve_evidence --> reflect: deep path / qualitative / Fast Gate failed (escalate)
  calculate --> final_answer: fast path + all calcs grounded & complete (2 LLM calls)
  calculate --> reflect: ungrounded/failed calc or deep path (escalate & retry)
  reflect --> final_answer: sufficient OR retry_count >= 2
  reflect --> refine_queries: insufficient AND retries left
  refine_queries --> retrieve_evidence
  refine_queries --> final_answer
  final_answer --> [*]
```

* **Fast Gate safety invariant:** Fast-path retrieval skips `reflect` only when `intent == "metric_lookup"`, `analysis.metrics` is non-empty, all requested metrics and years appear in retrieved passages, and no future realised year or missing quarter exists. Fast-path calculation skips `reflect` only when at least one calculation is `ok and grounded`, zero calculations are rejected/ungrounded, and all temporal checks pass. Any failure sets `escalated=True` in `reflect` and engages the full self-correcting retry loop.

### State (`app/agent/state.py`)

| Field | Reducer | Written by |
|---|---|---|
| `question`, `document_ids`, `documents` | overwrite | input |
| `route_mode`, `route_reason`, `escalated` | overwrite | `route_query`, `reflect` (adaptive mode) |
| `analysis: QuestionAnalysis` | overwrite | `route_query` / A |
| `plan`, `pending_tasks: list[SearchTask]` | overwrite | `fast_plan`, B, F |
| `evidence: list[Evidence]` | **merge, de-dupe by chunk id** | C |
| `queries_issued: list[str]` | append | C |
| `retrieval_round`, `retry_count` | overwrite | C, F |
| `calculations: list[CalculationResult]` | overwrite (recomputed each round) | D |
| `reflection: ReflectionResult` | overwrite | E |
| `final: FinalAnswer` | overwrite | G |
| `llm_calls: int` | sum | every LLM node |
| `trace: list[TraceEvent]`, `warnings` | append | every node |

### Nodes

| Node | LLM? | What it does | Deterministic safeguards |
|---|---|---|---|
| **R `route_query`** *(adaptive)* | no | zero-LLM triage (`fast` vs `deep`) | Multi-doc comparisons, unmatched company mentions, future realised years, and quarter asks always route to `deep`. |
| **FP `fast_plan`** *(adaptive)* | no | builds deterministic search tasks (`heuristic_plan`) | Dedupes queries, caps to `MAX_PLAN_TASKS`, costs 0 LLM calls. |
| **A `analyze_question`** | structured output `QuestionAnalysis` | intent, companies, years, metrics, calculation type | Years literally in the question are merged in; YoY with one year ⇒ adds prior year; rule-based fallback on LLM failure. |
| **B `plan_research`** | structured output `ResearchPlan` | 1–5 keyword queries, optionally scoped to a document | Dedupes, validates document ids, **adds one scoped task per document for comparisons**. |
| **C `retrieve_evidence`** | no | runs every pending query through the hybrid retriever | Evidence capped (`MAX_EVIDENCE_ITEMS`), stable `E#` ids, de-duplication across rounds. |
| **D `calculate`** | **tool calling** (`yoy_growth`, `percent_change`, `ratio`) | the model chooses tool + arguments read from evidence | Arguments validated by Pydantic; arithmetic in Python; **three grounding checks** (`grounded` flag): every input value must appear in cited evidence, claimed currency must not conflict with currencies printed in the passage, and computed % change must not contradict a % change printed next to the figure (`consistency.py`). |
| **E `reflect`** | structured output `ReflectionResult` | sufficiency, period/company match, conflicts, follow-up queries | **Hard gaps the model cannot override**: no evidence; required calculation without grounded result; requested year absent from all evidence. |
| **F `refine_queries`** | no | turns follow-up queries into new tasks | Drops already-issued queries; synonym fallback (e.g. revenue → net operating income); bounded by `AGENT_MAX_RETRY_ROUNDS=2`. |
| **G `final_answer`** | structured output `DraftAnswer` | direct answer, analysis, uncertainty with `[E#]` markers | No evidence ⇒ refusal without calling the model; unknown `[E#]` removed; uncited "answered" ⇒ downgraded to `partial`; **numbers not present in evidence or calculator output are flagged**; calculation table rendered from tool results, never from model text. |

Patterns adapted from the Google reference quickstart: typed graph state with additive reducers,
structured-output reflection (`is_sufficient`, `knowledge_gap`, `follow_up_queries`), a routing
function bounded by a max-loop counter, and a streaming activity timeline in the UI.
What differs: retrieval is over the user's own PDFs instead of Google Search, a dedicated
calculation node uses tool calling, reflection is combined with non-overridable deterministic
checks, and citations are validated against page-anchored evidence.

## 4. RAG design

* **Extraction.** `page.get_text("text")` (content-stream order). On HSBC's KPI pages `sort=True`
  interleaved two columns, so the default order was kept. PDF tables arrive one cell per line;
  `join_table_rows()` re-attaches numeric cells to their row label
  (`Profit before tax | 29,907 | 32,309 | 30,348`), which made table figures retrievable and
  readable for the model. (Verified on the real HSBC report in `tests/test_real_pdfs.py`.)
* **Chunking.** ~1200 characters with ~200 overlap on line boundaries; never across pages.
  When a pipe-delimited financial table spans multiple chunks on the same page, the most recent
  year/unit column header line(s) are repeated at the top of the continuation chunk so numbers
  keep their column context. The indexed text is prefixed with `[company | year | file | page N]`
  so company/year terms match lexically, while the stored/cited text stays verbatim.
* **Retrieval & Optional Stage-2 Reranking.** SQLite FTS5 (Porter stemming, BM25) + cosine similarity over normalised
  `bge-small-en-v1.5` embeddings held in an in-memory matrix per document, fused with RRF (k=60).
  Queries are tokenised into quoted terms and bigram phrases (no raw user syntax reaches FTS5).
  When `RERANKER_PROVIDER=fastembed` is enabled, the top `RERANKER_CANDIDATES` (24) Stage-1 hits are
  rescored by a local ONNX Cross-Encoder (`jinaai/jina-reranker-v1-turbo-en`, 1024-token context) and
  combined via 3-signal rank fusion `(1-w)/(20+r_rrf) + w/(20+r_ce)` (`w=0.4` by default; `w=1.0` for
  pure CE). Fusion prevents general-domain cross-encoders from demoting pipe-delimited financial tables
  behind narrative summaries while retaining their semantic recall gains.
* **Prompt budget.** At most `PROMPT_EVIDENCE_LIMIT` (8) passages per LLM call: the top 3 of each
  retrieval round are always kept so retry rounds can change the outcome.
* **Citations.** Every `[E#]` resolves to (document, page, chunk). The UI shows the best-matching
  sentence(s) of the chunk, the full verbatim passage, and a link to `/api/documents/{id}/file#page=N`.

## 5. Tool-calling mechanism

```mermaid
sequenceDiagram
  participant G as calculate node
  participant M as LLM (bind_tools)
  participant V as Pydantic validation
  participant P as Python calculator
  G->>M: question + evidence (untrusted, tagged) + 3 tool schemas
  M-->>G: tool_calls [yoy_growth{current_value, prior_value, units, periods, evidence_ids}]
  G->>V: validate args
  V->>P: MetricInput objects
  P-->>G: CalculationResult (value, display, warnings / error)
  G->>G: grounding: each input value found in cited evidence text?
```

Calculator checks: missing/NaN values, zero denominator, currency mismatch (no FX), percentage vs
amount, bps, scale conversion (bn ↔ m, with a warning), period ordering and gaps, negative bases,
percentage-point deltas for ratio metrics.

## 6. Security & cost controls

* Uploaded files: extension + MIME + magic-byte checks, size limit with bounded read, stored under a
  server-generated name, never executed; PyMuPDF only reads text.
* Prompt injection: document text is always wrapped in `<evidence>` tags with an explicit
  "untrusted data" instruction, and the agent has **no side-effecting tools** (read-only retrieval and
  pure calculators), so injected instructions cannot delete data or call external services.
  Output is post-validated (citations, numbers).
* Budgets: `AGENT_MAX_LLM_CALLS` (12), `AGENT_MAX_RETRY_ROUNDS` (2), `LLM_TIMEOUT_S`,
  `AGENT_TIMEOUT_S`, `recursion_limit=40`, evidence caps. When the call budget is exhausted the
  remaining nodes use deterministic fallbacks.
* Errors: every LLM node catches provider errors and falls back to rules (recorded as warnings in the
  answer); ingestion never crashes the server and records a user-facing reason.

## 7. Key trade-offs

| Decision | Alternative | Why |
|---|---|---|
| FastAPI + SSE running the graph in-process | LangGraph Server / `langgraph dev` (used by the reference) | One process, no LangGraph-platform dependency, document APIs live next to the agent; SSE is enough for node-level progress. |
| SQLite FTS5 + numpy cosine | Chroma / Qdrant / pgvector | Zero extra services, persistent, fast enough for a handful of annual reports (~2k chunks each). |
| fastembed (ONNX) | sentence-transformers / API embeddings | No PyTorch, no key, ~130 MB model, runs on CPU. |
| One OpenAI-compatible client | Provider-specific SDKs | Covers OpenAI, Gemini (OpenAI endpoint), DeepSeek, Ollama, vLLM with one code path. |
| Explicit `calculate` node with tool calling | Free-form ReAct agent | Bounded, auditable, cheaper; the graph decides *when* to calculate, the model only chooses *what*. |
| Zero-LLM triage + deterministic Fast Gate (`AGENT_ADAPTIVE_ROUTING`) | LLM router call or fixed 7-node pipeline | Saves 38–39% LLM calls & 42% cloud p50 latency on single-doc queries while never risking silent fast-path failures (ungrounded calcs or missing years auto-escalate to `reflect` & retries). |
| 3-signal RRF+CE Rank Fusion (`w=0.4`, opt-in ONNX) | Pure Cross-Encoder replacement (`w=1.0`) or API reranker | Pure CE dropped `Hit@1` `70% → 47.5%` on financial tables due to prose bias; RRF+CE fusion lifts `Hit@1` to `75.0%`, `Hit@6` to `95.0%`, `MRR` to `82.8%`, `Recall@6` to `92.5%` with zero recall regressions and zero API keys (opt-in because CPU ONNX adds ~2.2s/query). |
| Extractive no-LLM mode | Refuse to run without a key | The whole pipeline (upload → retrieval → routing → citations) is demonstrable without credentials; it is clearly labelled and never invents numbers. |
| Table-row heuristic | Camelot / `find_tables()` | `find_tables()` costs seconds per page on 370-page reports; the heuristic is O(lines) and fixed the main failure (label/value separation). Complex multi-header tables remain a limitation. |
| Windows `msvcp140.dll` preload | Pinning old onnxruntime | Anaconda ships an old C++ runtime that crashes recent onnxruntime; preloading the system DLL (guarded by `sys.platform == "win32"`, plus a subprocess probe) keeps current versions working on Windows while remaining a zero-cost no-op in Linux containers. |

## 8. Containerized Deployment Topology & Evaluation Architecture

### Docker / Nginx Runtime Topology
* `frontend` container (`node:22-alpine` builder → `nginx:1.27-alpine` runtime): compiles the React SPA with `VITE_API_BASE=""` (relative `/api/*` paths; no hardcoded `localhost` URLs), serves static assets, and reverse-proxies `/api/*` to `http://backend:8000` with `proxy_buffering off` and `proxy_read_timeout 300s` for unbuffered SSE streaming.
* `backend` container (`python:3.11-slim` + `libgomp1`, non-root `appuser`): mounts a named volume (`copilot_data:/app/data`) holding SQLite, uploaded PDFs, and cached `fastembed` ONNX weights (weights are never baked into the image). `compose.yaml` defines `extra_hosts: ["host.docker.internal:host-gateway"]` so containers can optionally call a host Ollama service on Windows, macOS, and Linux. See [DEPLOYMENT.md](DEPLOYMENT.md).

### Internal Evaluation Harness (`app/agent/baselines.py` + `eval/`)
To benchmark architecture choices fairly without duplicating retrieval or polluting public `/api/agent/*` endpoints, `app/agent/baselines.py` exposes an internal `run_eval_system(...)` entry point supporting three controlled configurations over the exact same SQLite corpus, `HybridRetriever`, `LLMResearchModel`, deterministic calculators, and citation/unverified-number post-processing:
* **A (`naive_rag`)**: single hybrid retrieval → single LLM synthesis (`NAIVE_RAG_SYSTEM`), no planning, no tools, no reflection, no retries.
* **B (`rag_tools`)**: single hybrid retrieval → heuristic calculation gating → deterministic tool calling + 3-layer grounding → final synthesis (ablation isolating tools without multi-step orchestration).
* **C (`full_agent`)**: the unchanged 7-node LangGraph StateGraph.

`LLMResearchModel` tracks per-call prompt/completion/total token usage from provider `usage_metadata` / `response_metadata` and falls back to `method="json_schema"` when a local OpenAI-compatible server echoes a Pydantic schema instead of structured arguments. See [eval/README.md](eval/README.md).
