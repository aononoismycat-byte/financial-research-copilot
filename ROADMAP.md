# Roadmap

Tracks post-MVP milestones already delivered in this repository alongside intentional next-horizon scope boundaries for a multi-user V2.

## Delivered Post-MVP Milestones
- [x] **One-Command Container & Proxy Stack:** Multi-stage `backend/Dockerfile` + `frontend/Dockerfile` (`nginx:1.27-alpine` unbuffered SSE reverse proxy), `compose.yaml` persistent volume, and Ubuntu GitHub Actions CI ([DEPLOYMENT.md](DEPLOYMENT.md)).
- [x] **Verified 60-Question Financial QA Benchmark:** `12 dev / 48 test` across 5 categories with `137` verbatim PDF quotes, `15` Python-recomputed formulas, and `10` programmatic absence checks ([eval/README.md](eval/README.md)).
- [x] **Eval-Driven Closed Loop (`v1 → v2`):** Root-cause fixes lifting held-out rule accuracy `83.3% → 96.7%`, cutting false refusals `20.8% → 4.2%`, and eliminating unsupported numeric claim warnings ([eval/reports/V1_VS_V2_COMPARISON.md](eval/reports/V1_VS_V2_COMPARISON.md)).
- [x] **Cross-Model & FinOps Benchmarking:** Controlled comparison between local `qwen3-8b-8k` (`$0` on-prem) and cloud `deepseek-v4.1-flash` ([eval/reports/LOCAL_VS_CLOUD_COMPARISON.md](eval/reports/LOCAL_VS_CLOUD_COMPARISON.md)).
- [x] **Adaptive Fast/Deep Routing (`D: adaptive_agent`):** Zero-LLM query triage + deterministic Fast Gate cutting LLM calls `-38%` to `-39%` and cloud median latency `-42.2%` while preserving auto-escalation self-correction ([eval/reports/cloud_deepseek_4way/BENCHMARK_REPORT.md](eval/reports/cloud_deepseek_4way/BENCHMARK_REPORT.md)).
- [x] **Stage-2 ONNX Cross-Encoder Reranker (`RRF+CE` Fusion):** 3-signal rank fusion (`jinaai/jina-reranker-v1-turbo-en`, `w=0.4`) overcoming prose-over-table bias and lifting single-shot Cloud `B` rule accuracy `86.7% → 93.3%` ([eval/reports/RERANKER_ABLATION.md](eval/reports/RERANKER_ABLATION.md)).

## Next-Horizon V2 Scope (Intentionally Deferred)

### Retrieval & Document Understanding
- [ ] Layout-aware structured table extraction (PyMuPDF `find_tables()` / Docling) storing explicit `(row_label, column_header, year, unit)` cells for nested multi-header grids.
- [ ] OCR fallback (PaddleOCR / Tesseract) for scanned image-only filings.
- [ ] Section-hierarchy breadcrumbs from PDF outlines/TOC (`Risk review > Credit risk > CRE`) attached to chunks.
- [ ] Optional GPU ExecutionProvider (`CUDAExecutionProvider`) for sub-100ms Cross-Encoder reranking on multi-query agent plans.

### Agent & Financial Tools
- [ ] Multi-turn conversation memory via LangGraph checkpointer (`SqliteSaver` / `AsyncPostgresSaver`) keyed by thread ID.
- [ ] Sign-aware accounting-parenthesis normalization in `yoy_growth` / `percent_change` for expense line items printed as `$(36,428)m`.
- [ ] Parallel per-document retrieval fan-out using LangGraph `Send` API for 5+ document comparison portfolios.
- [ ] Dated FX conversion tool (cross-currency arithmetic is currently refused by design).

### Product, Observability & Enterprise Ops
- [ ] Embedded PDF viewer pane with bounding-box highlight of cited `[E#]` snippets.
- [ ] OpenTelemetry / LangSmith trace export alongside built-in SSE timeline.
- [ ] Authentication, RBAC, and Postgres + `pgvector` multi-tenant storage for 100+ filing corpora.
- [ ] Permissive-license PDF parser backend adapter (`pypdf` / `pdfplumber`) as a drop-in alternative to AGPL-3.0 PyMuPDF for closed-source commercial deployments.
