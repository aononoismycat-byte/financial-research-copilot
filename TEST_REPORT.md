# Test Report — Financial Research Copilot

Date: 2026-11-23  
Environment: Windows 11, Python 3.11.4, Node.js 26.13, RTX 4060 Laptop GPU (8 GB VRAM), Ollama 0.40.17 (`qwen3-8b-8k`, Apache-2.0).

This report **explicitly separates** deterministic / mock-LLM tests from real-PDF and real-LLM verification. Mock passes are never presented as proof of real LLM quality.

---

## 1. Summary of Executed Tests

| Layer | Type | Scope | Command | Result |
|---|---|---|---|---|
| Backend unit & integration | Deterministic + **Mock LLM** (`ScriptedChatModel`) + Real PDF | Calculators, consistency checks, PDF/chunking, hybrid retrieval, LangGraph nodes/routing, FastAPI endpoints & SSE | `cd backend && pytest -q` | **100 passed**, 2 skipped (`live_llm` opt-in) in 5.63 s |
| Backend live-LLM pytest | **Real PDF + Real LLM** (`qwen3-8b-8k`, BM25) | Profit after tax YoY calculation & 2012 refusal | `RUN_LIVE_LLM=1 pytest -m live_llm -s -v` | **2 passed** (100 deselected) in 54.20 s |
| Backend 6-scenario E2E eval | **Real HTTP API + Real PDFs + Real `fastembed` + Real LLM** (`qwen3-8b-8k`) | All 6 acceptance scenarios (extraction, YoY calc, risks, refusal, conditional retry, two-bank comparison) | `python scripts/eval_scenarios.py` | **6 / 6 completed** (details in §4 & `docs/eval/real_model_results.md`) |
| Backend static lint | Static analysis | Ruff (`E, F, W, I, B, UP`) | `cd backend && ruff check app tests scripts` | **0 errors** |
| Frontend unit & component | Deterministic (Vitest + Testing Library) | SSE chunk parser, citation link formatting, `AnswerCard` grounded vs. rejected calculation states | `cd frontend && npm test` | **6 passed** (2 files) |
| Frontend lint & prod build | Static analysis + TypeScript + Vite | `oxlint`, `tsc -b`, `vite build` | `cd frontend && npx oxlint && npm run build` | **0 warnings, 0 errors**; bundle built |
| Browser E2E (live app) | **Real UI + Real API + Real PDFs + Real LLM** | Upload rejection (HTTP 415), document selection, SSE live trace, calculation table, citation click-to-source & PDF page links | Browser session on `http://127.0.0.1:5173` | **Verified** (screenshots in `docs/screenshots/`) |

---

## 2. Backend Automated Test Breakdown (102 tests total)

| File | Tests | LLM Mode | What is verified |
|---|---|---|---|
| `tests/test_financial_tools.py` | 32 | None (pure Python) | Unit parsing (`USD bn`, `$m`, `HK$ million`, `%`, `bps`), `yoy_growth`, `percent_change`, `ratio`, scale conversion warnings, currency mismatch, zero denominator, missing/NaN values, swapped/same periods, negative base, accounting negatives `(6,776)`, currency-in-text detection, Pydantic tool dispatch. |
| `tests/test_consistency.py` | 3 | None (pure Python) | Stated percentage-change extraction near printed figures and rejection of mismatched calculator inputs (regression test using verbatim HSBC Annual Report p.233 excerpt). |
| `tests/test_pdf_processing.py` | 22 | None (PyMuPDF) | Page numbering, `join_table_rows()`, whitespace cleanup, metadata detection & overrides, rejection of non-PDF / corrupt / image-only / encrypted PDFs, page-anchored chunking, overlap, **table-header preservation on chunk splits**, upload validation (400 / 413 / 415), filename sanitisation, SHA-256 deduplication. |
| `tests/test_retrieval_citations.py` | 9 | None (SQLite FTS5 + HashEmbedder) | Safe FTS5 query construction, page accuracy, document scoping, lexical-only & mismatched-embedding fallbacks, invalid `[E#]` removal, snippet alignment, unverified-number flagging. |
| `tests/test_agent_graph.py` | 16 | **Mock** (`ScriptedChatModel`) + Extractive | Real compiled LangGraph structure & conditional edges, metric lookup (skips `calculate`), calculation path & input grounding, ungrounded calculation rejection, currency-conflict rejection, 1-round retry recovery, 2-round retry bound, missing-year hard override, empty-evidence refusal without LLM call, LLM failure rule fallback, invalid citation downgrade, LLM call budget enforcement, prompt-injection containment, comparison document coverage, no-LLM extractive mode. |
| `tests/test_api.py` | 14 | Extractive + **Mock** (`ScriptedChatModel`) | `/api/health`, upload / list / get / file serving / delete, duplicate upload, 400 / 415 rejections, corrupt PDF marked `failed`, metadata `PATCH` + reindex, `/api/search`, request validation (422 / 404 / 409), E2E extractive `/api/agent/ask`, E2E mock-LLM SSE `/api/agent/stream`, SSE error propagation. |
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

## 6. Unverified Areas & Known Limitations

The following were **not** verified in this environment and are documented honestly:

* **Hosted commercial LLM APIs (OpenAI, Gemini, DeepSeek):** No API keys were configured in the environment. The OpenAI-compatible `ChatOpenAI` code path (`LLM_PROVIDER=openai`) *was* verified end-to-end against Ollama's OpenAI-compatible `/v1/chat/completions` endpoint with tool calling, but cloud provider quirks (e.g. rate limits, strict JSON schema modes, billing errors) have not been tested against live cloud endpoints.
* **OpenAI remote embeddings (`EMBEDDING_PROVIDER=openai`):** Code path implemented, not called against a live remote API. Local `fastembed` (`BAAI/bge-small-en-v1.5`), `hash`, and `none` (BM25) were all verified.
* **Scanned / image-only PDFs:** Intentionally rejected with an explicit error (OCR is out of scope; rejection is unit-tested).
* **Complex multi-header / rotated tables:** `join_table_rows()` and `chunker.py`'s header-carry heuristic handle standard annual-report income statements and note tables well, but nested sub-headers (e.g. quartile × salary/benefits grids like p.233) can still confuse smaller LLMs when no nearby narrative percentage exists to trigger consistency checking.
* **Concurrent embedding + query latency:** `FastEmbedder` serialises calls behind a threading lock; querying while a large 372-page PDF is simultaneously being embedded blocks query embedding until the current batch finishes (observed as 122.9 s in Browser Run 1 vs. 23.7 s when idle).
* **Multi-user / long-horizon stress tests:** Single-user local SQLite MVP; concurrency, auth, and multi-turn conversation memory are out of scope (tracked in [ROADMAP.md](ROADMAP.md)).
