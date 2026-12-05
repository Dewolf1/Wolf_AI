"""Evaluate TF-IDF baseline vs trained ONNX neural tool router on held-out test splits."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.build_router_data import INTENTS  # noqa: E402
from wolf_ai.config import get_settings  # noqa: E402
from wolf_ai.rag.asr_normalizer import normalize_asr_query  # noqa: E402
from wolf_ai.router import OnnxToolRouter  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate_tfidf_baseline(train_rows: list[dict], test_rows: list[dict]) -> dict:
    x_train = [normalize_asr_query(r["text"]).normalized_query for r in train_rows]
    y_train = [r["intent"] for r in train_rows]
    x_test = [normalize_asr_query(r["text"]).normalized_query for r in test_rows]
    y_test = [r["intent"] for r in test_rows]

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    clf = LogisticRegression(max_iter=1000, C=4.0)
    clf.fit(vec.fit_transform(x_train), y_train)

    latencies: list[float] = []
    preds: list[str] = []
    for text in x_test:
        t0 = time.perf_counter()
        preds.append(str(clf.predict(vec.transform([text]))[0]))
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model": "TF-IDF + LogisticRegression (CPU)",
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
        "p50_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_ms": round(float(np.percentile(latencies, 95)), 3),
    }


def evaluate_onnx_router(
    router: OnnxToolRouter,
    rows: list[dict],
    *,
    split_label: str = "eval",
) -> tuple[dict, list[dict]]:
    y_true: list[str] = []
    y_pred: list[str] = []
    latencies: list[float] = []
    errors: list[dict] = []

    for row in rows:
        expected = row.get("intent") or row.get("expected_intent")
        text = row.get("text") or row.get("query")
        pred = router.predict(text)
        y_true.append(expected)
        y_pred.append(pred.intent)
        latencies.append(pred.latency_ms)
        if pred.intent != expected:
            errors.append(
                {
                    "text": text,
                    "expected": expected,
                    "predicted": pred.intent,
                    "confidence": pred.confidence,
                }
            )

    labels = [label for label in INTENTS if label in set(y_true) | set(y_pred)]
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    per_class = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    summary = {
        "model": f"ONNX Neural MLP ({router.model_path.name}, {split_label}, n={len(rows)})"
        if router.is_ready
        else f"Heuristic Fallback ({split_label})",
        "backend": "onnxruntime" if router.is_ready else "heuristic_fallback",
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "p50_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_ms": round(float(np.percentile(latencies, 95)), 3),
        "labels": labels,
        "confusion_matrix": cm,
        "per_class_f1": {
            lbl: round(float(per_class[lbl]["f1-score"]), 4)
            for lbl in labels
            if lbl in per_class
        },
        "error_count": len(errors),
    }
    return summary, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Wolf AI tool routers")
    parser.add_argument("--strict", action="store_true", help="Fail if ONNX router misses thresholds")
    parser.add_argument("--check", action="store_true", help="Validate without modifying tracked report files")
    args = parser.parse_args()

    settings = get_settings()
    train_rows = _read_jsonl(PROJECT_ROOT / "training" / "data" / "train.jsonl")
    test_rows = _read_jsonl(PROJECT_ROOT / "training" / "data" / "test.jsonl")
    eval_cases = _read_jsonl(PROJECT_ROOT / "eval" / "dataset.jsonl")

    router = OnnxToolRouter(settings.router_model_path, settings.router_meta_path)
    tfidf_metrics = evaluate_tfidf_baseline(train_rows, test_rows)
    onnx_test_metrics, test_errors = evaluate_onnx_router(
        router, test_rows, split_label="disjoint test"
    )
    onnx_eval_metrics, eval_errors = evaluate_onnx_router(
        router, eval_cases, split_label="eval_dataset"
    )

    report = {
        "test_split_size": len(test_rows),
        "eval_dataset_size": len(eval_cases),
        "baselines": {
            "tfidf_logreg": tfidf_metrics,
            "onnx_neural_test": onnx_test_metrics,
            "onnx_neural_eval_48": onnx_eval_metrics,
        },
        "sample_errors": (test_errors + eval_errors)[:10],
    }

    if not args.check:
        reports_dir = PROJECT_ROOT / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "router_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if args.strict:
        if not router.is_ready:
            print("STRICT FAIL: ONNX model models/tool_router.onnx not found", file=sys.stderr)
            return 1
        if onnx_test_metrics["accuracy"] < 0.85 or onnx_eval_metrics["accuracy"] < 0.85:
            print("STRICT FAIL: ONNX router accuracy < 0.85", file=sys.stderr)
            return 1
        if onnx_test_metrics["p95_ms"] > 20.0:
            print("STRICT FAIL: ONNX router p95 latency > 20ms", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

