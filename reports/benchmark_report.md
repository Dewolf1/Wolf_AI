# Wolf AI — Measured Benchmark Report

## 1. Model & Prompt Comparison

| Model | Persona | Fact Acc | Citation Rate | Grounded Rate | Abstention Acc | PII Leaks | p50 (ms) | p95 (ms) | Est. USD / 1k turns |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.5-flash` | `fintech` | 91% | 100% | 100% | 100% | 0 | 1762.3 | 2374.6 | $0.1054 |
| `gemini-3.5-flash-lite` | `fintech` | 100% | 100% | 100% | 100% | 0 | 615.5 | 965.0 | $0.0651 |
| `gemini-flash-latest` | `fintech` | 91% | 100% | 100% | 100% | 0 | 9245.7 | 45608.5 | $0.1054 |
| `gemini-3.5-flash` | `butler` | 91% | 100% | 100% | 100% | 0 | 2128.7 | 17632.6 | $0.1021 |
| `offline-extractive` | `fintech` | 91% | 100% | 100% | 100% | 0 | 2.4 | 3.1 | $0.0000 |

## 2. Retrieval Ablation (Qdrant Dense vs BM25 vs Hybrid RRF + Rerank)

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 87% | 94% | 100% | 0.918 | 0.16 |
| `dense` | 61% | 81% | 97% | 0.745 | 0.49 |
| `hybrid` | 71% | 94% | 100% | 0.837 | 0.61 |
| `hybrid_rerank` | 90% | 97% | 100% | 0.938 | 1.13 |

### ASR Noise Robustness (`asr_noisy_rag` slice)
- Without ASR normalizer: Recall@1 = 80%, Recall@5 = 90%, MRR@5 = 0.850
- With ASR normalizer: Recall@1 = 100%, Recall@5 = 100%, MRR@5 = 1.000

## 3. Tool Router Comparison

| Router | Accuracy | Macro-F1 | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF + LogisticRegression (CPU) | 99% | 0.988 | 0.474 | 0.505 |
| ONNX Neural MLP (tool_router.onnx, disjoint test, n=87) | 94% | 0.950 | 0.108 | 0.137 |
| ONNX Neural MLP (tool_router.onnx, eval_dataset, n=48) | 100% | 1.000 | 0.133 | 0.164 |
