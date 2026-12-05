"""Train a PyTorch neural intent/tool router on GPU (RTX 2070) and export to ONNX."""

from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wolf_ai.rag.asr_normalizer import normalize_asr_query  # noqa: E402

from training.build_router_data import INTENTS  # noqa: E402

_WORD_RE = re.compile(r"\*99#|[a-z0-9]+\+1|[a-z0-9]+")


def extract_ngrams(text: str) -> list[str]:
    """Extract word unigrams/bigrams and boundary character 4-grams."""
    tokens = _WORD_RE.findall((text or "").lower())
    feats: list[str] = [f"w:{t}" for t in tokens]
    for i in range(len(tokens) - 1):
        feats.append(f"b:{tokens[i]}_{tokens[i + 1]}")
    for tok in tokens:
        padded = f"<{tok}>"
        if len(padded) >= 4:
            for i in range(len(padded) - 3):
                feats.append(f"c4:{padded[i:i + 4]}")
    return feats


def fit_tfidf_vocab(texts: list[str], *, min_df: int = 2) -> tuple[dict[str, int], list[float]]:
    """Build deterministic vocabulary and smooth IDF weights from training texts only."""
    df: Counter[str] = Counter()
    for text in texts:
        for feat in set(extract_ngrams(text)):
            df[feat] += 1

    vocab_terms = sorted(term for term, count in df.items() if count >= min_df)
    vocab = {term: idx for idx, term in enumerate(vocab_terms)}
    n_docs = len(texts)
    idf = [math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0 for term in vocab_terms]
    return vocab, idf


def transform_tfidf(texts: list[str], vocab: dict[str, int], idf: list[float]) -> np.ndarray:
    """Transform texts into L2-normalized float32 TF-IDF vectors."""
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        counts = Counter(extract_ngrams(text))
        for feat, cnt in counts.items():
            col = vocab.get(feat)
            if col is not None:
                mat[row_idx, col] = (1.0 + math.log(cnt)) * idf[col]
        norm = float(np.linalg.norm(mat[row_idx]))
        if norm > 0.0:
            mat[row_idx] /= norm
    return mat


def _load_split(path: Path) -> tuple[list[str], list[int]]:
    label_to_idx = {label: idx for idx, label in enumerate(INTENTS)}
    texts: list[str] = []
    labels: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        norm = normalize_asr_query(row["text"]).normalized_query
        texts.append(norm)
        labels.append(label_to_idx[row["intent"]])
    return texts, labels


def main() -> None:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = PROJECT_ROOT / "training" / "data"
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_texts, train_y = _load_split(data_dir / "train.jsonl")
    val_texts, val_y = _load_split(data_dir / "val.jsonl")

    vocab, idf = fit_tfidf_vocab(train_texts, min_df=2)
    x_train = transform_tfidf(train_texts, vocab, idf)
    x_val = transform_tfidf(val_texts, vocab, idf)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    class ResidualRouterNet(nn.Module):
        def __init__(self, in_dim: int, num_classes: int) -> None:
            super().__init__()
            self.linear_skip = nn.Linear(in_dim, num_classes)
            self.mlp = nn.Sequential(
                nn.Dropout(0.25),
                nn.Linear(in_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return 0.6 * self.linear_skip(x) + 0.4 * self.mlp(x)

    model = ResidualRouterNet(in_dim=len(vocab), num_classes=len(INTENTS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    train_ds = TensorDataset(
        torch.from_numpy(x_train).float(),
        torch.tensor(train_y, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    x_val_t = torch.from_numpy(x_val).float().to(device)
    y_val_t = torch.tensor(val_y, dtype=torch.long).to(device)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    epochs = 80
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(by)
            correct += int((logits.argmax(dim=1) == by).sum().item())
            total += len(by)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_acc = float((val_logits.argmax(dim=1) == y_val_t).float().mean().item())

        train_loss = total_loss / max(1, total)
        train_acc = correct / max(1, total)
        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, 20, 40, 60, 80):
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "train_acc": round(train_acc, 4),
                    "val_loss": round(val_loss, 4),
                    "val_acc": round(val_acc, 4),
                }
            )

    train_seconds = round(time.perf_counter() - t0, 3)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.cpu().eval()

    onnx_path = models_dir / "tool_router.onnx"
    dummy = torch.zeros((1, len(vocab)), dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    meta = {
        "intents": list(INTENTS),
        "feature_dim": len(vocab),
        "vocab": vocab,
        "idf": idf,
        "device_used": str(device),
        "device_name": device_name,
        "train_samples": len(train_texts),
        "val_samples": len(val_texts),
        "epochs": epochs,
        "best_val_acc": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "train_seconds": train_seconds,
        "history": history,
    }
    (models_dir / "tool_router_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    metrics_only = {k: v for k, v in meta.items() if k not in {"vocab", "idf"}}
    (reports_dir / "router_training_metrics.json").write_text(
        json.dumps(metrics_only, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics_only, indent=2))


if __name__ == "__main__":
    main()
