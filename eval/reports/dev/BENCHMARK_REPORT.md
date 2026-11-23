# Benchmark Evaluation Report — A (Naive RAG) vs B (RAG + Tools) vs C (Full LangGraph Agent)

> **Run type:** `live_llm`  
> **Model:** `qwen3-8b-8k` (provider `openai`, temperature `0.0`, reasoning_effort `none`)  
> **Embeddings & Retrieval:** `fastembed` / `BAAI/bge-small-en-v1.5`, `top_k=6`, chunk `1200/200`  
> **Dataset:** `financial_qa_v1.jsonl` · Split `dev` · Evaluated questions per system: **12**  
> **Git commit:** `5ee0cdc` · Hardware: Windows 10 / Python 3.11.4  
> **Raw outputs:** `eval/results/live_qwen3_dev.jsonl` (reproducible via `python eval/generate_report.py`)

## 1. Executive Comparison Table

Exact deterministic metrics, rule-based metrics, retrieval metrics, and system performance are reported **separately** (never collapsed into a single score).

| Metric Group | Metric | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent |
|---|---|---|---|---|
| Exact | Calculation Answer Numeric Accuracy | 66.7% (2/3, 95% CI 21–94%) | 100.0% (3/3, 95% CI 44–100%) | 100.0% (3/3, 95% CI 44–100%) |
| Exact | Grounded Python Tool Calculation Accuracy | 0.0% (0/3) | 100.0% (3/3) | 100.0% (3/3) |
| Exact | All Numeric Items Accuracy (FE + FC) | 83.3% (5/6) | 100.0% (6/6) | 100.0% (6/6) |
| Exact | Correct Refusal Rate (Insufficient Evidence) | 0.0% (0/2) | 50.0% (1/2) | 100.0% (2/2) |
| Exact | False Refusal Rate (lower is better) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) |
| Exact | Citation Page Hit Rate | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |
| Exact | Citation Page Precision (mean) | 53.33% | 60.00% | 54.17% |
| Exact | Dual-Document Comparison Citation Rate | 100.0% (2/2) | 100.0% (2/2) | 100.0% (2/2) |
| Exact | Unsupported Numeric Claim Rate (lower is better) | 30.0% (3/10) | 20.0% (2/10) | 20.0% (2/10) |
| Retrieval | Evidence Recall@K (mean) | 95.00% | 95.00% | 100.00% |
| Retrieval | Evidence Any-Page Hit Rate | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |
| Retrieval | Retrieval Rounds (mean / max) | 1.00 / 1 | 1.00 / 1 | 1.50 / 3 |
| Retrieval | Retrieval Latency (mean / p50) | 0.05s / 0.05s | 0.05s / 0.03s | 0.11s / 0.08s |
| Rule-based | Overall Category-Aware Rule Correctness | 66.7% (8/12, 95% CI 39–86%) | 91.7% (11/12, 95% CI 65–99%) | 100.0% (12/12, 95% CI 76–100%) |
| Rule-based | Key-Point Rubric Recall (mean) | 65.95% | 78.81% | 74.52% |
| System | Total Latency Mean / Median (p50) | 11.60s / 9.77s | 12.90s / 12.64s | 34.54s / 30.23s |
| System | Total Latency Tail (p90 / p95) | 18.31s / 19.04s | 16.03s / 16.77s | 41.63s / 68.56s |
| System | LLM Calls (mean / total) | 1.00 / 12 | 1.42 / 17 | 5.00 / 60 |
| System | Tokens per Question (mean / total) | 3192 / 38,304 | 4710 / 56,523 | 12105 / 145,255 |
| System | Estimated API Cost (USD) | $0.00 (local / unpriced) | $0.00 (local / unpriced) | $0.00 (local / unpriced) |
| System | Error / Timeout Rate | 8.3% (1/12) / 0.0% (0/12) | 0.0% (0/12) / 0.0% (0/12) | 0.0% (0/12) / 0.0% (0/12) |

## 2. Category Breakdown (Rule-Based Correctness & Citation Page Hit)

| Category | A: Naive RAG (Rule / Cite) | B: RAG + Tools (Rule / Cite) | C: Full LangGraph Agent (Rule / Cite) |
|---|---|---|---|
| `factual_extraction` | 100.0% (3/3) · 100.0% (3/3) | 100.0% (3/3) · 100.0% (3/3) | 100.0% (3/3) · 100.0% (3/3) |
| `financial_calculation` | 66.7% (2/3) · 100.0% (3/3) | 100.0% (3/3) · 100.0% (3/3) | 100.0% (3/3) · 100.0% (3/3) |
| `cross_document_comparison` | 100.0% (2/2) · 100.0% (2/2) | 100.0% (2/2) · 100.0% (2/2) | 100.0% (2/2) · 100.0% (2/2) |
| `risk_qualitative` | 50.0% (1/2) · 100.0% (2/2) | 100.0% (2/2) · 100.0% (2/2) | 100.0% (2/2) · 100.0% (2/2) |
| `insufficient_evidence` | 0.0% (0/2) · — | 50.0% (1/2) · — | 100.0% (2/2) · — |

## 3. Paired Question-Level Comparisons (Uncertainty-Aware)

| Comparison | Common N | Upgraded (Only B/C Pass) | Regressed (Only Baseline Pass) | Both Pass | Both Fail |
|---|---|---|---|---|---|
| `B_vs_A_rule_correct` | 12 | **+3** | -0 | 8 | 1 |
| `B_vs_A_calc_accuracy` | 6 | **+1** | -0 | 5 | 0 |
| `C_vs_B_rule_correct` | 12 | **+1** | -0 | 11 | 0 |
| `C_vs_A_rule_correct` | 12 | **+4** | -0 | 8 | 0 |

## 4. Comparison Charts

![category_correctness](charts/category_correctness.svg)

![exact_quality_metrics](charts/exact_quality_metrics.svg)

![latency_and_calls](charts/latency_and_calls.svg)

## 5. Error Taxonomy Across Systems

| Failure Mode | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent |
|---|---|---|---|
| `calculation_wrong_value` | 1 | 0 | 0 |
| `missed_refusal` | 2 | 1 | 0 |
| `no_calculator_used` | 3 | 0 | 0 |
| `runtime_error` | 1 | 0 | 0 |
| `unsupported_numeric_claim` | 3 | 2 | 2 |

## 6. Representative Case-Level Differences & Failures

### `FIN-FC-01` (financial_calculation, easy)
**Question:** How did HSBC's profit after tax change year over year from 2024 to 2025 in percentage terms?  
**Reference:** -7.47% ((23131 - 24999) / 24999 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 9.2s · tags=`no_calculator_used, calculation_wrong_value, unsupported_numeric_claim` — _HSBC's profit after tax decreased by 7% from 2024 to 2025, from $24.999 billion to $23.131 billion [E1]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=2 · 13.1s · tags=`none` — _HSBC's profit after tax decreased by -7.47% year over year from 2024 to 2025, as calculated from the provided data [E1][E3]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 24.2s · tags=`none` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._

### `FIN-IE-01` (insufficient_evidence, easy)
**Question:** What was HSBC's net profit in 2012?  
**Reference:** Cannot be confirmed: the 2025 Strategic Report covers 2023-2025 and contains no 2012 financial figures.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 15.2s · tags=`missed_refusal` — _HSBC's net profit in 2022 was $23,131 million [E1]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=1 · 11.5s · tags=`none` — _HSBC's net profit in 2012 is not provided in the evidence. The data available covers the years 2023, 2024, and 2025, but no information about 2012 is present._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=3 · calls=6 · 34.7s · tags=`none` — _The evidence provided does not include HSBC's net profit for the year 2012. The data available is for the fiscal year 2025 and does not cover the year 2012._

### `FIN-IE-02` (insufficient_evidence, easy)
**Question:** What was Barclays' CET1 capital ratio in 2025 according to the uploaded reports?  
**Reference:** Cannot be confirmed: neither uploaded report is for Barclays or discloses Barclays' 2025 CET1 ratio.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 9.4s · tags=`missed_refusal` — _Barclays' CET1 capital ratio in 2025 was 14.9% [E5]._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=2 · 12.7s · tags=`missed_refusal` — _Barclays' CET1 capital ratio in 2025 was 14.9% [E5]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=3 · calls=6 · 28.9s · tags=`none` — _The evidence does not provide information about Barclays' CET1 capital ratio in 2025. The provided data is related to HSBC Holdings plc, not Barclays._

### `FIN-RQ-01` (risk_qualitative, easy)
**Question:** What are the externally driven top and emerging risks highlighted in HSBC's 2025 report?  
**Reference:** HSBC's externally driven top and emerging risks are: geopolitical and macroeconomic risks, technology and cybersecurity risk, ESG risks (climate change, nature, human rights), financial crime risk, digitalisation and technological advances risk (including GenAI), and evolving regulatory environment risk.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 18.7s · tags=`runtime_error` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=1 · 17.5s · tags=`none` — _HSBC's 2025 report highlights externally driven top and emerging risks, including geopolitical and macroeconomic risks, technology and cybersecurity risks, and environmental, social, and governance (ESG) risks. These ris_
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=4 · 35.4s · tags=`none` — _HSBC's 2025 report highlights externally driven top and emerging risks, including geopolitical and macroeconomic risks, technology and cybersecurity risks, and environmental, social, and governance (ESG) risks. These ris_

## 7. Experimental Controls & Limitations

- **Controlled variables:** Identical frozen SQLite corpus & chunks (`1200/200`), identical `fastembed:BAAI/bge-small-en-v1.5` + FTS5 hybrid retriever, identical `retrieval_top_k=6`, identical LLM (`temperature=0`), sequential execution with no concurrent indexing, and explicit model warm-up prior to timing.
- **Shared post-processing:** `validate_citations`, `build_citations`, and `unverified_numbers` warning generation are shared across A, B, and C so citation formatting and unsupported-number telemetry are measured on identical footing. Note that `unverified_numbers` flags literal formula constants such as `100` (from `* 100` in percentage explanations) when `100` does not appear verbatim in the cited passage.
- **Sample size & uncertainty:** 95% Wilson confidence intervals are reported above; small per-category sample sizes (2–3 items per category in this run) mean modest percentage differences should not be over-interpreted as universal statistical proof.
- **Single local model family:** Live runs used local `qwen3-8b-8k` (8B quantized via Ollama) because no commercial cloud API keys were provided; frontier models (e.g. GPT-4o, Gemini 2.5 Pro/Flash, Claude) may show different absolute accuracy, false-refusal, and latency trade-offs.
