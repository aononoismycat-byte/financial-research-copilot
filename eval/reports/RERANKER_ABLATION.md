# Cross-Encoder Reranker Retrieval Ablation Report

> **Dataset:** `financial_qa_v1.jsonl` · Held-out Split `test` · Answerable questions: **40**  
> **Stage-1 Baseline:** SQLite FTS5 BM25 + `fastembed:BAAI/bge-small-en-v1.5` cosine (RRF `k=60`, `top_k=6`)  
> **Stage-2a Pure Cross-Encoder (`w_ce=1.0`):** Local ONNX `jinaai/jina-reranker-v1-turbo-en` reranking top `24` Stage-1 candidates directly  
> **Stage-2b RRF + Cross-Encoder Fusion (`w_ce=0.4`):** 3-signal rank fusion `(1-w)/(20+r_rrf) + w/(20+r_ce)` (selected on `dev`, evaluated untouched on `test`)

## 1. Overall Deterministic Retrieval Quality & Latency

| Metric | Stage-1: Hybrid RRF | Stage-2a: Pure CE (`w=1.0`) | Stage-2b: RRF+CE Fusion (`w=0.4`) | Fusion vs RRF Delta |
|---|---:|---:|---:|---:|
| **Hit@1** (Gold Page Ranked #1) | 70.0% | 47.5% | **75.0%** | **+5.0 pp** |
| **Hit@3** (Gold Page in Top-3) | 87.5% | 82.5% | **90.0%** | **+2.5 pp** |
| **Hit@6** (Any Gold Page in Top-6) | 90.0% | 95.0% | **95.0%** | **+5.0 pp** |
| **MRR@6** (Mean Reciprocal Rank) | 79.4% | 65.0% | **82.8%** | **+3.4 pp** |
| **Evidence Recall@6** (Per-Doc Gold Recall) | 88.8% | 92.5% | **92.5%** | **+3.8 pp** |
| **Dual-Doc Hit@6** (Comparison Both Banks, n=8) | 62.5% | 62.5% | **62.5%** | **+0.0 pp** |
| Retrieval Latency Mean / p50 / p95 (ms) | `39` / `34` / `66` ms | `2143` / `2251` / `2547` ms | `2296` / `2391` / `2893` ms | `+2257 ms` |
| Paired Changes (Fusion vs RRF) | — | — | Hit@1 `+5/-3` · MRR `+7/-5` · Recall `+2/-0` | — |

## 2. Category Breakdown (`Hit@1` / `MRR@6` / `Recall@6`)

| Category | N | Stage-1 Hybrid RRF | Stage-2a Pure CE | Stage-2b RRF+CE Fusion | Fusion vs RRF (MRR / Rec) |
|---|---:|---|---|---|---|
| `factual_extraction` | 12 | H@1 83.3% · MRR 87.5% · Rec 91.7% | H@1 50.0% · MRR 70.8% · Rec 100.0% | H@1 **83.3%** · MRR **87.5%** · Rec **91.7%** | **+0.0 pp / +0.0 pp** |
| `financial_calculation` | 12 | H@1 50.0% · MRR 70.8% · Rec 91.7% | H@1 25.0% · MRR 43.6% · Rec 91.7% | H@1 **58.3%** · MRR **74.3%** · Rec **100.0%** | **+3.5 pp / +8.3 pp** |
| `cross_document_comparison` | 8 | H@1 50.0% · MRR 59.4% · Rec 68.8% | H@1 50.0% · MRR 68.8% · Rec 75.0% | H@1 **62.5%** · MRR **71.2%** · Rec **75.0%** | **+11.9 pp / +6.2 pp** |
| `risk_qualitative` | 8 | H@1 100.0% · MRR 100.0% · Rec 100.0% | H@1 75.0% · MRR 84.4% · Rec 100.0% | H@1 **100.0%** · MRR **100.0%** · Rec **100.0%** | **+0.0 pp / +0.0 pp** |

## 3. Comparison Chart

![reranker_ablation](charts/reranker_ablation.svg)

## 4. Per-Question Changes (RRF+CE Fusion vs Stage-1 RRF)

- **REGRESSED** `FIN-FE-08` (factual_extraction): rank `1 -> 2`, Recall `100% -> 100%`
- **UPGRADED** `FIN-FE-14` (factual_extraction): rank `2 -> 1`, Recall `100% -> 100%`
- **UPGRADED** `FIN-FC-06` (financial_calculation): rank `2 -> 1`, Recall `100% -> 100%`
- **UPGRADED** `FIN-FC-09` (financial_calculation): rank `2 -> 1`, Recall `100% -> 100%`
- **REGRESSED** `FIN-FC-10` (financial_calculation): rank `1 -> 2`, Recall `100% -> 100%`
- **UPGRADED** `FIN-FC-11` (financial_calculation): rank `None -> 3`, Recall `0% -> 100%`
- **REGRESSED** `FIN-FC-12` (financial_calculation): rank `1 -> 4`, Recall `100% -> 100%`
- **REGRESSED** `FIN-FC-14` (financial_calculation): rank `2 -> 3`, Recall `100% -> 100%`
- **UPGRADED** `FIN-FC-15` (financial_calculation): rank `2 -> 1`, Recall `100% -> 100%`
- **UPGRADED** `FIN-CM-04` (cross_document_comparison): rank `None -> 2`, Recall `0% -> 50%`
- **UPGRADED** `FIN-CM-05` (cross_document_comparison): rank `2 -> 1`, Recall `100% -> 100%`
- **REGRESSED** `FIN-CM-08` (cross_document_comparison): rank `4 -> 5`, Recall `50% -> 50%`
