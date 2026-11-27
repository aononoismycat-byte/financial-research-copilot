# End-to-End Reranker Ablation — B (RAG + Tools) on Cloud DeepSeek-V4.1-Flash

> **Dataset:** `financial_qa_v1.jsonl` · Common evaluated questions per system: **30**  
> **B: RRF Only Raw:** `eval/results/live_deepseek_v41_flash_test30.jsonl` (90 rows)  
> **B: + RRF+CE Reranker Raw:** `eval/results/live_deepseek_v41_flash_rag_tools_rerank_test30.jsonl` (30 rows)  
> **Scoring invariance:** Both runs are scored identically by `eval/metrics.py` against frozen ground truth.

## B: RAG + Tools — B: RRF Only vs B: + RRF+CE Reranker

| Metric Group | Metric | B: RRF Only | B: + RRF+CE Reranker | Delta |
|---|---|---:|---:|---:|
| Exact | Calculation Answer Numeric Accuracy | 83.3% (5/6) | 100.0% (6/6) | +16.7 pp |
| Exact | Grounded Python Tool Accuracy | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp |
| Exact | All Numeric Items Accuracy (FE + FC) | 91.7% (11/12) | 100.0% (12/12) | +8.3 pp |
| Exact | Correct Refusal Rate (`insufficient_evidence`) | 83.3% (5/6) | 100.0% (6/6) | +16.7 pp |
| Exact | False Refusal Rate *(lower is better)* | 0.0% (0/24) | 4.2% (1/24) | +4.2 pp |
| Exact | Citation Page Hit Rate | 91.7% (22/24) | 91.7% (22/24) | 0.0 pp |
| Exact | Citation Page Precision (mean) | 70.5% | 73.6% | +3.1 pp |
| Exact | Dual-Document Citation Rate | 83.3% (5/6) | 83.3% (5/6) | 0.0 pp |
| Exact | Unsupported Numeric Claim Rate *(lower is better)* | 0.0% (0/24) | 4.2% (1/24) | +4.2 pp |
| Retrieval | Evidence Recall@K (mean) | 89.6% | 91.7% | +2.1 pp |
| Retrieval | Evidence Any-Page Hit Rate | 91.7% (22/24) | 95.8% (23/24) | +4.2 pp |
| Rule-based | Overall Category-Aware Rule Correctness | 86.7% (26/30) | 93.3% (28/30) | +6.7 pp |
| Rule-based | Key-Point Rubric Recall (mean) | 85.6% | 87.0% | +1.4 pp |
| System | Mean Latency (s) | 5.81s | 7.42s | +1.61s |
| System | Median Latency p50 (s) | 5.10s | 6.68s | +1.58s |
| System | Mean LLM Calls / Tokens per Q | 1.20 / 3,778 | 1.20 / 3,717 | 0.00 / -61 |
| System | Estimated API Cost (total / per 1k Q) | $0.0409 | $0.0402 ($1.34 / 1k q) | — |
| System | Error Rate | 0.0% (0/30) | 0.0% (0/30) | 0.0 pp |

### B: RAG + Tools — Category Correctness & Failure Modes

| Category | B: RRF Only Rule | B: + RRF+CE Reranker Rule | Delta | B: RRF Only Cite Hit | B: + RRF+CE Reranker Cite Hit |
|---|---:|---:|---:|---:|---:|
| `factual_extraction` | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp | 100.0% (6/6) | 100.0% (6/6) |
| `financial_calculation` | 83.3% (5/6) | 100.0% (6/6) | +16.7 pp | 100.0% (6/6) | 100.0% (6/6) |
| `cross_document_comparison` | 83.3% (5/6) | 66.7% (4/6) | -16.7 pp | 66.7% (4/6) | 66.7% (4/6) |
| `risk_qualitative` | 83.3% (5/6) | 100.0% (6/6) | +16.7 pp | 100.0% (6/6) | 100.0% (6/6) |
| `insufficient_evidence` | 83.3% (5/6) | 100.0% (6/6) | +16.7 pp | — | — |

| Failure Mode Tag | B: RRF Only | B: + RRF+CE Reranker | Delta |
|---|---:|---:|---:|
| `calculation_wrong_value` | 1 | 0 | -1 |
| `false_refusal` | 0 | 1 | +1 |
| `missed_refusal` | 1 | 0 | -1 |
| `missing_citation` | 0 | 1 | +1 |
| `one_sided_comparison` | 1 | 1 | 0 |
| `retrieval_miss` | 2 | 1 | -1 |
| `unsupported_numeric_claim` | 0 | 1 | +1 |
| `wrong_citation_page` | 2 | 1 | -1 |

## Question-Level Outcome Changes (Upgrades & Regressions)

### B: RAG + Tools (5 changed item(s))
- **CHANGED** `FIN-CM-04` (cross_document_comparison): rule `False->False`, status `partial->partial`, tags `['retrieval_miss', 'one_sided_comparison', 'wrong_citation_page'] -> ['false_refusal', 'one_sided_comparison', 'missing_citation']`
- **REGRESSED** `FIN-CM-08` (cross_document_comparison): rule `True->False`, status `answered->answered`, tags `[] -> []`
- **UPGRADED** `FIN-FC-07` (financial_calculation): rule `False->True`, status `answered->answered`, tags `['calculation_wrong_value'] -> ['unsupported_numeric_claim']`
- **UPGRADED** `FIN-IE-06` (insufficient_evidence): rule `False->True`, status `partial->partial`, tags `['missed_refusal'] -> []`
- **UPGRADED** `FIN-RQ-05` (risk_qualitative): rule `False->True`, status `answered->answered`, tags `[] -> []`

