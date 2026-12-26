# 🐺 Wolf AI — Voice-First Personal & Domain ML Assistant

**Wolf AI** began as a JARVIS-inspired real-time desktop voice assistant built on LiveKit Agents and Google Realtime Voice. It has been engineered into a **measurable, production-grade Voice + RAG ML system** with a pluggable knowledge base (currently showcased on Indian **UPI / NPCI / RBI** fintech docs), a GPU-trained `<1ms` ONNX intent router, PII & hallucination guardrails, stateful memory, and a 48-case automated evaluation suite.

---

## System Architecture

```mermaid
flowchart LR
    U["Voice or Text Input"] --> P["PII Redactor and ASR Normalizer"]
    P --> R["ONNX Tool Router (0.11ms p50)"]
    R -->|fintech_rag| C["Semantic FAQ Cache"]
    C -->|miss| H["Hybrid RAG (Qdrant Dense + BM25 + RRF + Rerank)"]
    C -->|hit| G["Abstention and Faithfulness Gate"]
    H --> G
    R -->|os_or_web_tool| T["Hardened Async Tools"]
    M["Qdrant / Mem0 Session Memory"] --> G
    G --> L["Gemini LLM or Extractive Cited Response"]
    T --> L
    L --> LOG["JSONL Turn Logger and Eval Dashboard"]
```

---

## Key ML & Voice Engineering Highlights

- **Hybrid Voice-RAG with Citations**: Section-aware chunking over markdown docs (`data/fintech_docs/`) indexed in **Qdrant** + **BM25**, fused with **Reciprocal Rank Fusion (RRF)** and reranked, returning inline `[doc_id#section]` citations.
- **Voice ASR Robustness & Semantic Cache**: Normalizes phonetic speech-to-text errors (`"u p i light"` -> `"UPI Lite"`, `"t plus one"` -> `"T+1"`, `"a f a"` -> `"AFA"`), boosting noisy-transcript `Recall@1` from **80% -> 100%**, backed by a cosine-similarity FAQ cache.
- **GPU-Trained ONNX Intent Router (`0.11ms` p50)**: Trained a PyTorch residual MLP classifier on an `NVIDIA GeForce RTX 2070` (`1.64s`, 80 epochs) over `train`-only TF-IDF word/subword n-grams and exported to `models/tool_router.onnx` (`94.25%` accuracy on disjoint held-out test phrasings, `100%` on the 48-case eval set).
- **Fintech Safety Guardrails**:
  - **PII Redaction**: Masks UPI VPAs, PAN, Aadhaar, `+91` phone numbers, Luhn-valid card numbers, and emails *before* logging or external web searches (`0` leaks).
  - **Abstention & Faithfulness**: Refuses out-of-domain / trap queries (`100%` trap abstention, `0%` false abstentions) and verifies numeric claims against retrieved evidence.
- **Dual LiveKit Voice Modes + Stateful Memory**: Switch cleanly between Google `RealtimeModel` (Speech-to-Speech) and modular `Silero VAD + Google STT (en-IN) + Gemini LLM + Google TTS (en-IN)`, plus Qdrant/Mem0 preference memory with slot contradiction resolution.
- **Hardened Async OS & Web Tools**: Moved synchronous DuckDuckGo and Wikipedia calls to `asyncio.to_thread` with timeouts, URL scheme allowlisting (`http`/`https`), and media path validation.

---

## Measured Benchmarks

All metrics below are generated directly from the repository evaluation scripts ([eval/run_retrieval_eval.py](eval/run_retrieval_eval.py), [eval/run_router_eval.py](eval/run_router_eval.py), and [eval/compare_models.py](eval/compare_models.py)) and archived in [reports/benchmark_report.md](reports/benchmark_report.md) and [reports/dashboard.html](reports/dashboard.html).

### 1. Hybrid RAG Retrieval Ablation (`n = 31` RAG queries)

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 87% | 94% | 100% | 0.918 | 0.16 |
| `dense` (Qdrant) | 61% | 81% | 97% | 0.745 | 0.49 |
| `hybrid` (RRF) | 71% | 94% | 100% | 0.837 | 0.61 |
| **`hybrid_rerank`** | **90%** | **97%** | **100%** | **0.938** | **1.13** |

**ASR Noise Robustness (`n = 10` noisy voice transcripts):**
- Without ASR normalizer: `Recall@1 = 80%`, `Recall@5 = 90%`, `MRR@5 = 0.850`
- With ASR normalizer: **`Recall@1 = 100%`**, **`Recall@5 = 100%`**, **`MRR@5 = 1.000`**

**Guardrail Performance (`n = 7` adversarial/trap queries + `n = 6` PII queries):**
- Trap Abstention Accuracy: **`100%`** (`0%` hallucination bypass) | False Abstention Rate: **`0%`** | PII Leaks: **`0`**

### 2. Tool Router Comparison (9 Intents)

| Router | Accuracy | Macro-F1 | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF + LogisticRegression (CPU, disjoint test `n=87`) | 99% | 0.988 | 0.474 | 0.505 |
| **ONNX Neural MLP (`tool_router.onnx`, disjoint test `n=87`)** | **94%** | **0.950** | **0.108** | **0.137** |
| **ONNX Neural MLP (`tool_router.onnx`, `eval_dataset` `n=48`)** | **100%** | **1.000** | **0.133** | **0.164** |

### 3. Model & Prompt Comparison (`n = 14` representative slice)

| Model | Persona | Fact Acc | Citations | Grounded | Abstention | PII Leaks | p50 (ms) | p95 (ms) | Est. USD / 1k turns |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.5-flash` | `fintech` | 91% | 100% | 100% | 100% | 0 | 1762.3 | 2374.6 | $0.1054 |
| **`gemini-3.5-flash-lite`** | **`fintech`** | **100%** | **100%** | **100%** | **100%** | **0** | **615.5** | **965.0** | **$0.0651** |
| `gemini-flash-latest` | `fintech` | 91% | 100% | 100% | 100% | 0 | 9245.7 | 45608.5 | $0.1054 |
| `gemini-3.5-flash` | `butler` | 91% | 100% | 100% | 100% | 0 | 2128.7 | 17632.6 | $0.1021 |
| `offline-extractive` | `fintech` | 91% | 100% | 100% | 100% | 0 | 2.4 | 3.1 | $0.0000 |

> **Why `gemini-3.5-flash-lite` is the default**: Measured benchmarks showed `gemini-3.5-flash-lite` delivered **2.8x lower p50 latency** (`615.5ms` vs. `1762.3ms`), **100% factual accuracy**, zero free-tier rate-limit throttling, and the lowest cost per 1k turns.

---

## Using Wolf as Your Personal JARVIS or Switching Knowledge Domains

Wolf AI preserves both personalities and lets you swap knowledge bases cleanly:
- **Switch Persona**: Set `WOLF_PERSONA_MODE=butler` in `.env` for the classic sarcastic JARVIS butler persona, or `fintech` for cited payments support.
- **Switch Voice Architecture**: Set `WOLF_VOICE_MODE=realtime` (Google Realtime S2S) or `pipeline` (`Silero VAD` + `STT` + `LLM` + `TTS`).
- **Swap the RAG Domain**:
  1. Replace the `.md` files in `data/fintech_docs/` with your own section-headed Markdown files (`# Title`, `## Section`).
  2. Update `_SLOTS["topic"]` in [training/build_router_data.py](training/build_router_data.py) and re-train `models/tool_router.onnx`:
     ```bash
     venv/bin/python training/build_router_data.py
     uv run --no-project --python 3.12 --with torch --with onnxscript --with onnx python training/train_router.py
     ```
  3. Update [eval/dataset.jsonl](eval/dataset.jsonl) with questions for your new docs and re-run the eval suite.

---

## Quickstart

### 1. Install Dependencies
```bash
git clone https://github.com/Dewolf1/Wolf_AI.git
cd Wolf_AI
python3 -m venv venv
venv/bin/pip install -r requirements.txt
cp .env.example .env   # fill in LIVEKIT_* and GOOGLE_API_KEY
```

### 2. Offline CLI & Trace Dashboard
```bash
venv/bin/python -m wolf_ai.cli ask --offline --dry-run-tools "What is the UPI Lite per transaction limit?"
venv/bin/python -m wolf_ai.cli stats
venv/bin/python dashboard/build_dashboard.py   # opens via reports/dashboard.html
```

### 3. Real-Time Voice Agent
```bash
venv/bin/python agent.py start
```

#### Native desktop overlay

With the worker running, launch the floating wolf from a second terminal in the repository. On Linux, install your distribution’s PortAudio runtime first.

```bash
venv/bin/pip install '.[desktop]'
venv/bin/python overlay/desktop.py
```

Click the wolf to start or end a microphone session. Drag the logo to move it. The cyan rings follow the microphone and turn periwinkle with Wolf’s reply. Press **C** while Wolf has focus, or right-click and choose **Subtitles**, to toggle captions beneath the logo. Subtitles start hidden. **Esc** closes Wolf.

An amber sweep shows that Wolf is connecting. The microphone opens once the worker publishes its audio track. If the ring turns red, hover over the wolf for the error, then click to retry. The client closes a session that receives no worker track within 15 seconds or no audible greeting within 25 seconds of starting audio.

### 4. Run Tests, Evals & Linting
```bash
venv/bin/ruff check wolf_ai tools.py agent.py eval training tests dashboard
venv/bin/python -m pytest -v tests
venv/bin/python eval/run_retrieval_eval.py --strict
venv/bin/python eval/run_router_eval.py --strict
venv/bin/python eval/compare_models.py --strict   # add --live to query Gemini API
venv/bin/python eval/analyze_failures.py
```

---

## Project Structure

```text
Wolf_AI/
├── agent.py                     # LiveKit voice entrypoint (realtime & Silero VAD pipeline modes)
├── tools.py                     # LiveKit @function_tool wrappers + search_fintech_knowledge
├── wolf_ai/
│   ├── config.py                # Typed runtime settings & thresholds
│   ├── prompts.py               # Fintech cited & JARVIS butler instructions
│   ├── router.py                # <1ms ONNX Runtime intent/tool classifier
│   ├── engine.py                # Unified orchestration (PII -> ASR norm -> Router -> RAG -> Guardrails)
│   ├── memory.py                # Qdrant/Mem0 stateful user memory with contradiction resolution
│   ├── tools_core.py            # Async-safe OS & web tools with URL/path validation
│   ├── logging_utils.py         # Structured JSONL turn telemetry
│   ├── cli.py                   # Offline Typer CLI (`ask`, `stats`)
│   ├── rag/                     # Markdown chunker, ASR normalizer, embeddings, Qdrant+BM25 retriever, cache
│   └── guardrails/              # PII redactor, abstention gate, numeric/citation faithfulness check
├── data/fintech_docs/           # 8 curated NPCI / UPI / RBI markdown knowledge documents
├── training/                    # Disjoint dataset builder & PyTorch CUDA -> ONNX trainer
├── models/                      # Pre-trained tool_router.onnx & vocabulary/IDF metadata
├── eval/                        # 48-case eval set, retrieval/router/model benchmarks, failure analyzer
├── reports/                     # Measured benchmark_report.md, JSON reports & dashboard.html
├── dashboard/                   # Standalone HTML observability report generator
└── tests/                       # 17 unit & integration tests
```

---

## License & Author
MIT License — originally built by **Mohd Adeeb**, expanded into a measured Voice + Fintech ML system.
