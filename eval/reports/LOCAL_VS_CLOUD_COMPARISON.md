# Cross-Model & FinOps Comparison — Local Qwen3-8B (Ollama) vs Cloud DeepSeek-V4.1-Flash

> **Dataset:** `financial_qa_v1.jsonl` · Common evaluated questions per system: **30**  
> **Local Qwen3-8B (v2) Raw:** `eval/results/live_qwen3_test30_v2.jsonl` (90 rows)  
> **Cloud DeepSeek-V4.1-Flash Raw:** `eval/results/live_deepseek_v41_flash_test30.jsonl` (90 rows)  
> **Scoring invariance:** Both runs are scored identically by `eval/metrics.py` against frozen ground truth.

## C: Full LangGraph Agent — Local Qwen3-8B (v2) vs Cloud DeepSeek-V4.1-Flash

| Metric Group | Metric | Local Qwen3-8B (v2) | Cloud DeepSeek-V4.1-Flash | Delta |
|---|---|---:|---:|---:|
| Exact | Calculation Answer Numeric Accuracy | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp |
| Exact | Grounded Python Tool Accuracy | 100.0% (6/6) | 83.3% (5/6) | -16.7 pp |
| Exact | All Numeric Items Accuracy (FE + FC) | 100.0% (12/12) | 100.0% (12/12) | 0.0 pp |
| Exact | Correct Refusal Rate (`insufficient_evidence`) | 83.3% (5/6) | 100.0% (6/6) | +16.7 pp |
| Exact | False Refusal Rate *(lower is better)* | 4.2% (1/24) | 8.3% (2/24) | +4.2 pp |
| Exact | Citation Page Hit Rate | 91.7% (22/24) | 95.8% (23/24) | +4.2 pp |
| Exact | Citation Page Precision (mean) | 61.6% | 76.0% | +14.4 pp |
| Exact | Dual-Document Citation Rate | 100.0% (6/6) | 83.3% (5/6) | -16.7 pp |
| Exact | Unsupported Numeric Claim Rate *(lower is better)* | 0.0% (0/24) | 0.0% (0/24) | 0.0 pp |
| Retrieval | Evidence Recall@K (mean) | 95.8% | 93.8% | -2.1 pp |
| Retrieval | Evidence Any-Page Hit Rate | 100.0% (24/24) | 100.0% (24/24) | 0.0 pp |
| Rule-based | Overall Category-Aware Rule Correctness | 96.7% (29/30) | 93.3% (28/30) | -3.3 pp |
| Rule-based | Key-Point Rubric Recall (mean) | 80.6% | 77.5% | -3.1 pp |
| System | Mean Latency (s) | 25.05s | 19.56s | -5.49s |
| System | Median Latency p50 (s) | 23.76s | 18.59s | -5.17s |
| System | Mean LLM Calls / Tokens per Q | 4.53 / 10,178 | 4.63 / 10,630 | +0.10 / +452 |
| System | Estimated API Cost (total / per 1k Q) | $0.00 (local) | $0.1136 ($3.79 / 1k q) | — |
| System | Error Rate | 0.0% (0/30) | 0.0% (0/30) | 0.0 pp |

### C: Full LangGraph Agent — Category Correctness & Failure Modes

| Category | Local Qwen3-8B (v2) Rule | Cloud DeepSeek-V4.1-Flash Rule | Delta | Local Qwen3-8B (v2) Cite Hit | Cloud DeepSeek-V4.1-Flash Cite Hit |
|---|---:|---:|---:|---:|---:|
| `factual_extraction` | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `financial_calculation` | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp | 83.3% (5/6) | 100.0% (6/6) |
| `cross_document_comparison` | 100.0% (6/6) | 66.7% (4/6) | -33.3 pp | 83.3% (5/6) | 83.3% (5/6) |
| `risk_qualitative` | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `insufficient_evidence` | 83.3% (5/6) | 100.0% (6/6) | +16.7 pp | — | — |

| Failure Mode Tag | Local Qwen3-8B (v2) | Cloud DeepSeek-V4.1-Flash | Delta |
|---|---:|---:|---:|
| `false_refusal` | 1 | 2 | +1 |
| `missed_refusal` | 1 | 0 | -1 |
| `one_sided_comparison` | 0 | 1 | +1 |
| `wrong_citation_page` | 2 | 1 | -1 |

## B: RAG + Tools — Local Qwen3-8B (v2) vs Cloud DeepSeek-V4.1-Flash

| Metric Group | Metric | Local Qwen3-8B (v2) | Cloud DeepSeek-V4.1-Flash | Delta |
|---|---|---:|---:|---:|
| Exact | Calculation Answer Numeric Accuracy | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp |
| Exact | Grounded Python Tool Accuracy | 66.7% (4/6) | 83.3% (5/6) | +16.7 pp |
| Exact | All Numeric Items Accuracy (FE + FC) | 91.7% (11/12) | 91.7% (11/12) | 0.0 pp |
| Exact | Correct Refusal Rate (`insufficient_evidence`) | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp |
| Exact | False Refusal Rate *(lower is better)* | 20.8% (5/24) | 0.0% (0/24) | -20.8 pp |
| Exact | Citation Page Hit Rate | 91.7% (22/24) | 91.7% (22/24) | 0.0 pp |
| Exact | Citation Page Precision (mean) | 60.8% | 70.5% | +9.7 pp |
| Exact | Dual-Document Citation Rate | 66.7% (4/6) | 83.3% (5/6) | +16.7 pp |
| Exact | Unsupported Numeric Claim Rate *(lower is better)* | 16.7% (4/24) | 0.0% (0/24) | -16.7 pp |
| Retrieval | Evidence Recall@K (mean) | 89.6% | 89.6% | 0.0 pp |
| Retrieval | Evidence Any-Page Hit Rate | 91.7% (22/24) | 91.7% (22/24) | 0.0 pp |
| Rule-based | Overall Category-Aware Rule Correctness | 83.3% (25/30) | 86.7% (26/30) | +3.3 pp |
| Rule-based | Key-Point Rubric Recall (mean) | 79.8% | 85.6% | +5.8 pp |
| System | Mean Latency (s) | 11.61s | 5.81s | -5.80s |
| System | Median Latency p50 (s) | 10.62s | 5.10s | -5.52s |
| System | Mean LLM Calls / Tokens per Q | 1.20 / 4,002 | 1.20 / 3,778 | 0.00 / -224 |
| System | Estimated API Cost (total / per 1k Q) | $0.00 (local) | $0.0409 ($1.36 / 1k q) | — |
| System | Error Rate | 0.0% (0/30) | 0.0% (0/30) | 0.0 pp |

### B: RAG + Tools — Category Correctness & Failure Modes

| Category | Local Qwen3-8B (v2) Rule | Cloud DeepSeek-V4.1-Flash Rule | Delta | Local Qwen3-8B (v2) Cite Hit | Cloud DeepSeek-V4.1-Flash Cite Hit |
|---|---:|---:|---:|---:|---:|
| `factual_extraction` | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `financial_calculation` | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `cross_document_comparison` | 66.7% (4/6) | 83.3% (5/6) | +16.7 pp | 66.7% (4/6) | 66.7% (4/6) |
| `risk_qualitative` | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `insufficient_evidence` | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp | — | — |

| Failure Mode Tag | Local Qwen3-8B (v2) | Cloud DeepSeek-V4.1-Flash | Delta |
|---|---:|---:|---:|
| `calculation_wrong_value` | 1 | 1 | 0 |
| `false_refusal` | 5 | 0 | -5 |
| `missed_refusal` | 1 | 1 | 0 |
| `one_sided_comparison` | 2 | 1 | -1 |
| `retrieval_miss` | 2 | 2 | 0 |
| `ungrounded_calculation` | 2 | 0 | -2 |
| `unsupported_numeric_claim` | 4 | 0 | -4 |
| `wrong_citation_page` | 2 | 2 | 0 |

## A: Naive RAG — Local Qwen3-8B (v2) vs Cloud DeepSeek-V4.1-Flash

| Metric Group | Metric | Local Qwen3-8B (v2) | Cloud DeepSeek-V4.1-Flash | Delta |
|---|---|---:|---:|---:|
| Exact | Calculation Answer Numeric Accuracy | 33.3% (2/6) | 33.3% (2/6) | 0.0 pp |
| Exact | Grounded Python Tool Accuracy | 0.0% (0/6) | 0.0% (0/6) | 0.0 pp |
| Exact | All Numeric Items Accuracy (FE + FC) | 66.7% (8/12) | 66.7% (8/12) | 0.0 pp |
| Exact | Correct Refusal Rate (`insufficient_evidence`) | 50.0% (3/6) | 83.3% (5/6) | +33.3 pp |
| Exact | False Refusal Rate *(lower is better)* | 0.0% (0/24) | 0.0% (0/24) | 0.0 pp |
| Exact | Citation Page Hit Rate | 87.5% (21/24) | 91.7% (22/24) | +4.2 pp |
| Exact | Citation Page Precision (mean) | 55.6% | 70.8% | +15.3 pp |
| Exact | Dual-Document Citation Rate | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp |
| Exact | Unsupported Numeric Claim Rate *(lower is better)* | 25.0% (6/24) | 12.5% (3/24) | -12.5 pp |
| Retrieval | Evidence Recall@K (mean) | 89.6% | 89.6% | 0.0 pp |
| Retrieval | Evidence Any-Page Hit Rate | 91.7% (22/24) | 91.7% (22/24) | 0.0 pp |
| Rule-based | Overall Category-Aware Rule Correctness | 70.0% (21/30) | 70.0% (21/30) | 0.0 pp |
| Rule-based | Key-Point Rubric Recall (mean) | 81.2% | 79.2% | -2.0 pp |
| System | Mean Latency (s) | 11.24s | 4.90s | -6.34s |
| System | Median Latency p50 (s) | 10.67s | 4.65s | -6.02s |
| System | Mean LLM Calls / Tokens per Q | 1.00 / 3,105 | 1.00 / 2,846 | 0.00 / -259 |
| System | Estimated API Cost (total / per 1k Q) | $0.00 (local) | $0.0309 ($1.03 / 1k q) | — |
| System | Error Rate | 0.0% (0/30) | 0.0% (0/30) | 0.0 pp |

### A: Naive RAG — Category Correctness & Failure Modes

| Category | Local Qwen3-8B (v2) Rule | Cloud DeepSeek-V4.1-Flash Rule | Delta | Local Qwen3-8B (v2) Cite Hit | Cloud DeepSeek-V4.1-Flash Cite Hit |
|---|---:|---:|---:|---:|---:|
| `factual_extraction` | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `financial_calculation` | 33.3% (2/6) | 33.3% (2/6) | 0.0 pp | 83.3% (5/6) | 100.0% (6/6) |
| `cross_document_comparison` | 83.3% (5/6) | 66.7% (4/6) | -16.7 pp | 66.7% (4/6) | 66.7% (4/6) |
| `risk_qualitative` | 83.3% (5/6) | 66.7% (4/6) | -16.7 pp | 100.0% (6/6) | 100.0% (6/6) |
| `insufficient_evidence` | 50.0% (3/6) | 83.3% (5/6) | +33.3 pp | — | — |

| Failure Mode Tag | Local Qwen3-8B (v2) | Cloud DeepSeek-V4.1-Flash | Delta |
|---|---:|---:|---:|
| `calculation_wrong_value` | 4 | 4 | 0 |
| `missed_refusal` | 3 | 1 | -2 |
| `no_calculator_used` | 6 | 6 | 0 |
| `one_sided_comparison` | 1 | 1 | 0 |
| `retrieval_miss` | 2 | 2 | 0 |
| `unsupported_numeric_claim` | 6 | 3 | -3 |
| `wrong_citation_page` | 3 | 2 | -1 |

## Optional LLM-as-a-Judge Comparison (Open-Ended Categories, Exploratory Only)

| System | Local Qwen3-8B (v2) Pass Rate (F / C / G) | Cloud DeepSeek-V4.1-Flash Pass Rate (F / C / G) | Delta Pass Rate |
|---|---|---|---|
| A: Naive RAG | 33.3% (3.33 / 3.17 / 3.0) | 58.3% (4.08 / 3.42 / 3.92) | +25.0 pp |
| B: RAG + Tools | 41.7% (3.33 / 3.17 / 3.08) | 66.7% (4.5 / 3.5 / 4.17) | +25.0 pp |
| C: Full LangGraph Agent | 58.3% (3.58 / 3.42 / 3.33) | 50.0% (4.5 / 3.08 / 3.75) | -8.3 pp |

## Question-Level Outcome Changes (Upgrades & Regressions)

### C: Full LangGraph Agent (9 changed item(s))
- **CHANGED** `FIN-CM-03` (cross_document_comparison): rule `True->True`, status `answered->answered`, tags `['wrong_citation_page'] -> []`
- **CHANGED** `FIN-CM-04` (cross_document_comparison): rule `True->True`, status `answered->partial`, tags `[] -> []`
- **CHANGED** `FIN-CM-05` (cross_document_comparison): rule `True->True`, status `answered->partial`, tags `[] -> []`
- **REGRESSED** `FIN-CM-06` (cross_document_comparison): rule `True->False`, status `answered->partial`, tags `[] -> []`
- **REGRESSED** `FIN-CM-07` (cross_document_comparison): rule `True->False`, status `insufficient_evidence->insufficient_evidence`, tags `['false_refusal'] -> ['false_refusal', 'one_sided_comparison', 'wrong_citation_page']`
- **CHANGED** `FIN-FC-04` (financial_calculation): rule `True->True`, status `answered->answered`, tags `['wrong_citation_page'] -> []`
- **CHANGED** `FIN-FE-09` (factual_extraction): rule `True->True`, status `answered->insufficient_evidence`, tags `[] -> ['false_refusal']`
- **UPGRADED** `FIN-IE-06` (insufficient_evidence): rule `False->True`, status `answered->insufficient_evidence`, tags `['missed_refusal'] -> []`
- **CHANGED** `FIN-RQ-05` (risk_qualitative): rule `True->True`, status `answered->partial`, tags `[] -> []`

### B: RAG + Tools (10 changed item(s))
- **CHANGED** `FIN-CM-04` (cross_document_comparison): rule `False->False`, status `insufficient_evidence->partial`, tags `['retrieval_miss', 'false_refusal', 'one_sided_comparison', 'wrong_citation_page'] -> ['retrieval_miss', 'one_sided_comparison', 'wrong_citation_page']`
- **UPGRADED** `FIN-CM-05` (cross_document_comparison): rule `False->True`, status `insufficient_evidence->partial`, tags `['false_refusal', 'one_sided_comparison'] -> []`
- **CHANGED** `FIN-CM-08` (cross_document_comparison): rule `True->True`, status `insufficient_evidence->answered`, tags `['false_refusal'] -> []`
- **UPGRADED** `FIN-FC-06` (financial_calculation): rule `False->True`, status `insufficient_evidence->answered`, tags `['false_refusal', 'ungrounded_calculation', 'calculation_wrong_value', 'unsupported_numeric_claim'] -> []`
- **REGRESSED** `FIN-FC-07` (financial_calculation): rule `True->False`, status `answered->answered`, tags `['ungrounded_calculation', 'unsupported_numeric_claim'] -> ['calculation_wrong_value']`
- **CHANGED** `FIN-FE-04` (factual_extraction): rule `True->True`, status `answered->answered`, tags `['unsupported_numeric_claim'] -> []`
- **CHANGED** `FIN-FE-06` (factual_extraction): rule `True->True`, status `answered->answered`, tags `['unsupported_numeric_claim'] -> []`
- **REGRESSED** `FIN-IE-06` (insufficient_evidence): rule `True->False`, status `insufficient_evidence->partial`, tags `[] -> ['missed_refusal']`
- **UPGRADED** `FIN-IE-07` (insufficient_evidence): rule `False->True`, status `answered->insufficient_evidence`, tags `['missed_refusal'] -> []`
- **CHANGED** `FIN-RQ-05` (risk_qualitative): rule `False->False`, status `insufficient_evidence->answered`, tags `['false_refusal'] -> []`

### A: Naive RAG (13 changed item(s))
- **CHANGED** `FIN-CM-04` (cross_document_comparison): rule `False->False`, status `partial->partial`, tags `['retrieval_miss', 'one_sided_comparison', 'wrong_citation_page', 'unsupported_numeric_claim'] -> ['retrieval_miss', 'one_sided_comparison', 'wrong_citation_page']`
- **CHANGED** `FIN-CM-06` (cross_document_comparison): rule `True->True`, status `partial->answered`, tags `[] -> []`
- **REGRESSED** `FIN-CM-08` (cross_document_comparison): rule `True->False`, status `partial->answered`, tags `[] -> []`
- **CHANGED** `FIN-FC-04` (financial_calculation): rule `False->False`, status `answered->answered`, tags `['no_calculator_used', 'calculation_wrong_value', 'unsupported_numeric_claim'] -> ['no_calculator_used', 'calculation_wrong_value']`
- **CHANGED** `FIN-FC-07` (financial_calculation): rule `False->False`, status `answered->answered`, tags `['no_calculator_used', 'calculation_wrong_value', 'wrong_citation_page'] -> ['no_calculator_used', 'calculation_wrong_value', 'unsupported_numeric_claim']`
- **CHANGED** `FIN-FE-04` (factual_extraction): rule `True->True`, status `answered->answered`, tags `['unsupported_numeric_claim'] -> []`
- **CHANGED** `FIN-FE-06` (factual_extraction): rule `True->True`, status `answered->answered`, tags `['unsupported_numeric_claim'] -> []`
- **UPGRADED** `FIN-IE-03` (insufficient_evidence): rule `False->True`, status `answered->insufficient_evidence`, tags `['missed_refusal'] -> []`
- **CHANGED** `FIN-IE-04` (insufficient_evidence): rule `True->True`, status `partial->insufficient_evidence`, tags `[] -> []`
- **REGRESSED** `FIN-IE-06` (insufficient_evidence): rule `True->False`, status `insufficient_evidence->partial`, tags `[] -> ['missed_refusal']`
- **UPGRADED** `FIN-IE-07` (insufficient_evidence): rule `False->True`, status `answered->insufficient_evidence`, tags `['missed_refusal'] -> []`
- **UPGRADED** `FIN-IE-08` (insufficient_evidence): rule `False->True`, status `answered->insufficient_evidence`, tags `['missed_refusal'] -> []`
- **REGRESSED** `FIN-RQ-06` (risk_qualitative): rule `True->False`, status `answered->answered`, tags `[] -> []`

