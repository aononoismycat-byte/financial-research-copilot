# Evaluation-Driven Iteration Report — v1 (Baseline) vs v2 (Post-Fix)

> **Dataset:** `financial_qa_v1.jsonl` · Common evaluated questions per system: **30**  
> **v1 Raw:** `eval/results/live_qwen3_test30.jsonl` (90 rows)  
> **v2 Raw:** `eval/results/live_qwen3_test30_v2.jsonl` (90 rows)  
> **Scoring invariance:** Both v1 and v2 are scored identically by `eval/metrics.py` against frozen ground truth.

## C: Full LangGraph Agent — Before (v1) vs After (v2)

| Metric Group | Metric | v1 (Before) | v2 (After) | Delta (v2 − v1) |
|---|---|---:|---:|---:|
| Exact | Calculation Answer Numeric Accuracy | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp |
| Exact | Grounded Python Tool Accuracy | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp |
| Exact | All Numeric Items Accuracy (FE + FC) | 100.0% (12/12) | 100.0% (12/12) | 0.0 pp |
| Exact | Correct Refusal Rate (`insufficient_evidence`) | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp |
| Exact | False Refusal Rate *(lower is better)* | 20.8% (5/24) | 4.2% (1/24) | -16.7 pp |
| Exact | Citation Page Hit Rate | 95.8% (23/24) | 91.7% (22/24) | -4.2 pp |
| Exact | Citation Page Precision (mean) | 70.4% | 61.6% | -8.8 pp |
| Exact | Dual-Document Citation Rate | 66.7% (4/6) | 100.0% (6/6) | +33.3 pp |
| Exact | Unsupported Numeric Claim Rate *(lower is better)* | 25.0% (6/24) | 0.0% (0/24) | -25.0 pp |
| Retrieval | Evidence Recall@K (mean) | 95.8% | 95.8% | 0.0 pp |
| Retrieval | Evidence Any-Page Hit Rate | 100.0% (24/24) | 100.0% (24/24) | 0.0 pp |
| Rule-based | Overall Category-Aware Rule Correctness | 83.3% (25/30) | 96.7% (29/30) | +13.3 pp |
| Rule-based | Key-Point Rubric Recall (mean) | 69.5% | 80.6% | +11.1 pp |
| System | Mean Latency (s) | 33.93s | 25.05s | -8.89s |
| System | Median Latency p50 (s) | 26.36s | 23.76s | -2.60s |
| System | Mean LLM Calls / Tokens per Q | 4.77 / 11,847 | 4.53 / 10,178 | -0.23 / -1669 |
| System | Error Rate | 0.0% (0/30) | 0.0% (0/30) | 0.0 pp |

### C: Full LangGraph Agent — Category Correctness & Failure Modes

| Category | v1 Rule Correct | v2 Rule Correct | Delta | v1 Cite Hit | v2 Cite Hit |
|---|---:|---:|---:|---:|---:|
| `factual_extraction` | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `financial_calculation` | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp | 100.0% (6/6) | 83.3% (5/6) |
| `cross_document_comparison` | 33.3% (2/6) | 100.0% (6/6) | +66.7 pp | 83.3% (5/6) | 83.3% (5/6) |
| `risk_qualitative` | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `insufficient_evidence` | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp | — | — |

| Failure Mode Tag | v1 Count | v2 Count | Delta |
|---|---:|---:|---:|
| `false_refusal` | 5 | 1 | -4 |
| `missed_refusal` | 1 | 1 | 0 |
| `one_sided_comparison` | 2 | 0 | -2 |
| `unsupported_numeric_claim` | 6 | 0 | -6 |
| `wrong_citation_page` | 1 | 2 | +1 |

## B: RAG + Tools — Before (v1) vs After (v2)

| Metric Group | Metric | v1 (Before) | v2 (After) | Delta (v2 − v1) |
|---|---|---:|---:|---:|
| Exact | Calculation Answer Numeric Accuracy | 100.0% (6/6) | 83.3% (5/6) | -16.7 pp |
| Exact | Grounded Python Tool Accuracy | 100.0% (6/6) | 66.7% (4/6) | -33.3 pp |
| Exact | All Numeric Items Accuracy (FE + FC) | 100.0% (12/12) | 91.7% (11/12) | -8.3 pp |
| Exact | Correct Refusal Rate (`insufficient_evidence`) | 66.7% (4/6) | 83.3% (5/6) | +16.7 pp |
| Exact | False Refusal Rate *(lower is better)* | 4.2% (1/24) | 20.8% (5/24) | +16.7 pp |
| Exact | Citation Page Hit Rate | 87.5% (21/24) | 91.7% (22/24) | +4.2 pp |
| Exact | Citation Page Precision (mean) | 58.7% | 60.8% | +2.1 pp |
| Exact | Dual-Document Citation Rate | 83.3% (5/6) | 66.7% (4/6) | -16.7 pp |
| Exact | Unsupported Numeric Claim Rate *(lower is better)* | 25.0% (6/24) | 16.7% (4/24) | -8.3 pp |
| Retrieval | Evidence Recall@K (mean) | 89.6% | 89.6% | 0.0 pp |
| Retrieval | Evidence Any-Page Hit Rate | 91.7% (22/24) | 91.7% (22/24) | 0.0 pp |
| Rule-based | Overall Category-Aware Rule Correctness | 80.0% (24/30) | 83.3% (25/30) | +3.3 pp |
| Rule-based | Key-Point Rubric Recall (mean) | 72.9% | 79.8% | +6.9 pp |
| System | Mean Latency (s) | 14.18s | 11.61s | -2.57s |
| System | Median Latency p50 (s) | 14.05s | 10.62s | -3.43s |
| System | Mean LLM Calls / Tokens per Q | 1.30 / 4,256 | 1.20 / 4,002 | -0.10 / -254 |
| System | Error Rate | 0.0% (0/30) | 0.0% (0/30) | 0.0 pp |

### B: RAG + Tools — Category Correctness & Failure Modes

| Category | v1 Rule Correct | v2 Rule Correct | Delta | v1 Cite Hit | v2 Cite Hit |
|---|---:|---:|---:|---:|---:|
| `factual_extraction` | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `financial_calculation` | 100.0% (6/6) | 83.3% (5/6) | -16.7 pp | 100.0% (6/6) | 100.0% (6/6) |
| `cross_document_comparison` | 50.0% (3/6) | 66.7% (4/6) | +16.7 pp | 50.0% (3/6) | 66.7% (4/6) |
| `risk_qualitative` | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `insufficient_evidence` | 66.7% (4/6) | 83.3% (5/6) | +16.7 pp | — | — |

| Failure Mode Tag | v1 Count | v2 Count | Delta |
|---|---:|---:|---:|
| `calculation_wrong_value` | 0 | 1 | +1 |
| `false_refusal` | 1 | 5 | +4 |
| `missed_refusal` | 2 | 1 | -1 |
| `one_sided_comparison` | 1 | 2 | +1 |
| `retrieval_miss` | 2 | 2 | 0 |
| `ungrounded_calculation` | 0 | 2 | +2 |
| `unsupported_numeric_claim` | 6 | 4 | -2 |
| `wrong_citation_page` | 3 | 2 | -1 |

## A: Naive RAG — Before (v1) vs After (v2)

| Metric Group | Metric | v1 (Before) | v2 (After) | Delta (v2 − v1) |
|---|---|---:|---:|---:|
| Exact | Calculation Answer Numeric Accuracy | 33.3% (2/6) | 33.3% (2/6) | 0.0 pp |
| Exact | Grounded Python Tool Accuracy | 0.0% (0/6) | 0.0% (0/6) | 0.0 pp |
| Exact | All Numeric Items Accuracy (FE + FC) | 66.7% (8/12) | 66.7% (8/12) | 0.0 pp |
| Exact | Correct Refusal Rate (`insufficient_evidence`) | 50.0% (3/6) | 50.0% (3/6) | 0.0 pp |
| Exact | False Refusal Rate *(lower is better)* | 0.0% (0/24) | 0.0% (0/24) | 0.0 pp |
| Exact | Citation Page Hit Rate | 87.5% (21/24) | 87.5% (21/24) | 0.0 pp |
| Exact | Citation Page Precision (mean) | 58.0% | 55.6% | -2.4 pp |
| Exact | Dual-Document Citation Rate | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp |
| Exact | Unsupported Numeric Claim Rate *(lower is better)* | 29.2% (7/24) | 25.0% (6/24) | -4.2 pp |
| Retrieval | Evidence Recall@K (mean) | 89.6% | 89.6% | 0.0 pp |
| Retrieval | Evidence Any-Page Hit Rate | 91.7% (22/24) | 91.7% (22/24) | 0.0 pp |
| Rule-based | Overall Category-Aware Rule Correctness | 70.0% (21/30) | 70.0% (21/30) | 0.0 pp |
| Rule-based | Key-Point Rubric Recall (mean) | 81.2% | 81.2% | 0.0 pp |
| System | Mean Latency (s) | 13.32s | 11.24s | -2.08s |
| System | Median Latency p50 (s) | 11.29s | 10.67s | -0.62s |
| System | Mean LLM Calls / Tokens per Q | 1.00 / 3,105 | 1.00 / 3,105 | 0.00 / +0 |
| System | Error Rate | 0.0% (0/30) | 0.0% (0/30) | 0.0 pp |

### A: Naive RAG — Category Correctness & Failure Modes

| Category | v1 Rule Correct | v2 Rule Correct | Delta | v1 Cite Hit | v2 Cite Hit |
|---|---:|---:|---:|---:|---:|
| `factual_extraction` | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `financial_calculation` | 33.3% (2/6) | 33.3% (2/6) | 0.0 pp | 83.3% (5/6) | 83.3% (5/6) |
| `cross_document_comparison` | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp | 66.7% (4/6) | 66.7% (4/6) |
| `risk_qualitative` | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `insufficient_evidence` | 50.0% (3/6) | 50.0% (3/6) | 0.0 pp | — | — |

| Failure Mode Tag | v1 Count | v2 Count | Delta |
|---|---:|---:|---:|
| `calculation_wrong_value` | 4 | 4 | 0 |
| `missed_refusal` | 3 | 3 | 0 |
| `no_calculator_used` | 6 | 6 | 0 |
| `one_sided_comparison` | 1 | 1 | 0 |
| `retrieval_miss` | 2 | 2 | 0 |
| `unsupported_numeric_claim` | 7 | 6 | -1 |
| `wrong_citation_page` | 3 | 3 | 0 |

## Optional LLM-as-a-Judge Comparison (Open-Ended Categories, Exploratory Only)

| System | v1 Pass Rate (F / C / G) | v2 Pass Rate (F / C / G) | Delta Pass Rate |
|---|---|---|---|
| A: Naive RAG | 41.7% (3.5 / 3.17 / 3.25) | 33.3% (3.33 / 3.17 / 3.0) | -8.3 pp |
| B: RAG + Tools | 41.7% (3.5 / 3.17 / 3.25) | 41.7% (3.33 / 3.17 / 3.08) | 0.0 pp |
| C: Full LangGraph Agent | 41.7% (3.08 / 2.92 / 2.75) | 58.3% (3.58 / 3.42 / 3.33) | +16.7 pp |

## Question-Level Outcome Changes (Upgrades & Regressions)

### C: Full LangGraph Agent (12 changed item(s))
- **UPGRADED** `FIN-CM-03` (cross_document_comparison): rule `False->True`, status `insufficient_evidence->answered`, tags `['false_refusal', 'one_sided_comparison', 'wrong_citation_page', 'unsupported_numeric_claim'] -> ['wrong_citation_page']`
- **UPGRADED** `FIN-CM-05` (cross_document_comparison): rule `False->True`, status `insufficient_evidence->answered`, tags `['false_refusal', 'one_sided_comparison'] -> []`
- **UPGRADED** `FIN-CM-06` (cross_document_comparison): rule `False->True`, status `answered->answered`, tags `[] -> []`
- **CHANGED** `FIN-CM-07` (cross_document_comparison): rule `True->True`, status `answered->insufficient_evidence`, tags `[] -> ['false_refusal']`
- **UPGRADED** `FIN-CM-08` (cross_document_comparison): rule `False->True`, status `insufficient_evidence->answered`, tags `['false_refusal'] -> []`
- **CHANGED** `FIN-FC-04` (financial_calculation): rule `True->True`, status `answered->answered`, tags `['unsupported_numeric_claim'] -> ['wrong_citation_page']`
- **CHANGED** `FIN-FC-05` (financial_calculation): rule `True->True`, status `insufficient_evidence->answered`, tags `['false_refusal', 'unsupported_numeric_claim'] -> []`
- **CHANGED** `FIN-FC-06` (financial_calculation): rule `True->True`, status `answered->answered`, tags `['unsupported_numeric_claim'] -> []`
- **CHANGED** `FIN-FC-07` (financial_calculation): rule `True->True`, status `answered->answered`, tags `['unsupported_numeric_claim'] -> []`
- **CHANGED** `FIN-FC-09` (financial_calculation): rule `True->True`, status `insufficient_evidence->answered`, tags `['false_refusal', 'unsupported_numeric_claim'] -> []`
- **UPGRADED** `FIN-IE-04` (insufficient_evidence): rule `False->True`, status `answered->insufficient_evidence`, tags `['missed_refusal'] -> []`
- **REGRESSED** `FIN-IE-06` (insufficient_evidence): rule `True->False`, status `insufficient_evidence->answered`, tags `[] -> ['missed_refusal']`

### B: RAG + Tools (11 changed item(s))
- **REGRESSED** `FIN-CM-05` (cross_document_comparison): rule `True->False`, status `partial->insufficient_evidence`, tags `[] -> ['false_refusal', 'one_sided_comparison']`
- **UPGRADED** `FIN-CM-06` (cross_document_comparison): rule `False->True`, status `partial->answered`, tags `[] -> []`
- **UPGRADED** `FIN-CM-08` (cross_document_comparison): rule `False->True`, status `answered->insufficient_evidence`, tags `['wrong_citation_page'] -> ['false_refusal']`
- **CHANGED** `FIN-FC-04` (financial_calculation): rule `True->True`, status `answered->answered`, tags `['unsupported_numeric_claim'] -> []`
- **CHANGED** `FIN-FC-05` (financial_calculation): rule `True->True`, status `answered->answered`, tags `['unsupported_numeric_claim'] -> []`
- **REGRESSED** `FIN-FC-06` (financial_calculation): rule `True->False`, status `answered->insufficient_evidence`, tags `['unsupported_numeric_claim'] -> ['false_refusal', 'ungrounded_calculation', 'calculation_wrong_value', 'unsupported_numeric_claim']`
- **CHANGED** `FIN-FC-07` (financial_calculation): rule `True->True`, status `answered->answered`, tags `['unsupported_numeric_claim'] -> ['ungrounded_calculation', 'unsupported_numeric_claim']`
- **CHANGED** `FIN-FC-09` (financial_calculation): rule `True->True`, status `answered->answered`, tags `['unsupported_numeric_claim'] -> []`
- **CHANGED** `FIN-FE-06` (factual_extraction): rule `True->True`, status `answered->answered`, tags `[] -> ['unsupported_numeric_claim']`
- **UPGRADED** `FIN-IE-08` (insufficient_evidence): rule `False->True`, status `answered->insufficient_evidence`, tags `['missed_refusal'] -> []`
- **CHANGED** `FIN-RQ-05` (risk_qualitative): rule `False->False`, status `answered->insufficient_evidence`, tags `[] -> ['false_refusal']`

### A: Naive RAG (1 changed item(s))
- **CHANGED** `FIN-FC-07` (financial_calculation): rule `False->False`, status `answered->answered`, tags `['no_calculator_used', 'calculation_wrong_value', 'wrong_citation_page', 'unsupported_numeric_claim'] -> ['no_calculator_used', 'calculation_wrong_value', 'wrong_citation_page']`

