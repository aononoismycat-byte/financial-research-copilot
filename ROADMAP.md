# Roadmap (out of scope for the current version)

Ideas noted during development; intentionally **not** implemented to keep the MVP scope.

## Retrieval & documents
- Proper table extraction (PyMuPDF `find_tables()` / Camelot) for selected financial-statement pages, storing
  tables as structured rows with column headers (year, unit) so column→year mapping is explicit.
- OCR fallback (Tesseract / PaddleOCR) for scanned reports.
- Cross-encoder re-ranking (e.g. `bge-reranker-base`) after RRF.
- Section-aware chunking using the PDF outline/TOC (attach "Risk review > Liquidity" to each chunk).
- Automatic fiscal-period detection per table column.

## Agent
- Conversation memory / follow-up questions (LangGraph checkpointer keyed by thread id).
- Parallel per-query retrieval with LangGraph `Send` (as in the reference project) once queries become expensive.
- Answer-level self-consistency check (second pass verifying each sentence against its citations).
- Structured extraction of a small "financial facts" table per document at ingest time for exact lookups.
- FX conversion tool with dated rates (currently cross-currency calculations are refused).

## Evaluation
- Golden Q&A set (≥50 questions over several banks) with automatic scoring of numeric accuracy and citation precision.
- Benchmark hosted models (GPT-4o-mini, Gemini 2.5 Flash, DeepSeek) vs. the local Qwen3-8B.
- LangSmith / OpenTelemetry tracing.

## Product / ops
- Docker Compose for one-command start.
- Authentication and per-user document isolation.
- PDF viewer embedded in the UI with highlight of the cited passage.
- Postgres + pgvector if the corpus grows beyond a few dozen reports.
- Commercial-license-friendly PDF backend option (pypdf) because PyMuPDF is AGPL.
