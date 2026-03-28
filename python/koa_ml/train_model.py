"""
Train KOA MLP from feature CSV (prefer koa_features_py.csv from build_dataset).

Pipeline: build_dataset -> train_model -> uvicorn (see python/requirements.txt comments).

Run from repo:  cd python && python -m koa_ml.train_model
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from koa_ml.model_def import KOAMLP

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"


def load_feature_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load tab or whitespace separated CSV: 16 features + label column."""
    data = np.loadtxt(csv_path, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    x = data[:, :-1].astype(np.float64)
    y = data[:, -1].astype(np.int64)
    return x, y


def _resolve_default_csv() -> Path:
    py_csv = REPO_ROOT / "koa_features_py.csv"
    legacy = REPO_ROOT / "koa_features.csv"
    if py_csv.is_file():
        return py_csv
    if legacy.is_file():
        print(
            "WARNING: koa_features_py.csv not found; using koa_features.csv (MATLAB-built).\n"
            "  The web app uses Python Haralick; train on Python features for matching predictions.\n"
            "  Run:  cd python && python -m koa_ml.build_dataset"
        )
        return legacy
    raise FileNotFoundError(
        f"No dataset found. Create {py_csv} (run koa_ml.build_dataset) or pass --csv."
    )


def _class_weights_tensor(y_train_idx: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    """Balanced class weights aligned with logits indices 0..num_classes-1."""
    present = np.unique(y_train_idx)
    cw = compute_class_weight(class_weight="balanced", classes=present, y=y_train_idx)
    w = np.ones(num_classes, dtype=np.float32)
    for c, wt in zip(present, cw):
        w[int(c)] = float(wt)
    return torch.tensor(w, dtype=torch.float32, device=device)


def train(
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_split: float | None = 0.2,
    patience: int = 12,
    dropout: float = 0.15,
    random_state: int = 42,
    device: torch.device | None = None,
) -> tuple[KOAMLP, StandardScaler, list[str], dict]:
    """
    Fits StandardScaler on training split only (no leakage).
    With val_split > 0: AdamW, class-weighted loss, best val-accuracy checkpoint, early stopping.
    With val_split None/0: train on all data, scaler on all, no early stopping.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    classes = sorted(np.unique(y).tolist())
    num_classes = len(classes)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[int(v)] for v in y], dtype=np.int64)

    use_val = val_split is not None and val_split > 0

    if use_val:
        x_tr_raw, x_va_raw, y_tr, y_va = train_test_split(
            x,
            y_idx,
            test_size=val_split,
            stratify=y_idx,
            random_state=random_state,
        )
        scaler = StandardScaler()
        scaler.fit(x_tr_raw)
        x_tr = scaler.transform(x_tr_raw)
        x_va = scaler.transform(x_va_raw)
    else:
        scaler = StandardScaler()
        scaler.fit(x)
        x_tr = scaler.transform(x)
        y_tr = y_idx
        x_va = y_va = None

    x_tr_t = torch.tensor(x_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    train_ds = TensorDataset(x_tr_t, y_tr_t)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = KOAMLP(
        num_features=x.shape[1],
        num_classes=num_classes,
        dropout=dropout if use_val else 0.0,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ce_weight = _class_weights_tensor(y_tr, num_classes, device)
    loss_fn = nn.CrossEntropyLoss(weight=ce_weight)

    best_val_acc = -1.0
    best_state: dict | None = None
    patience_left = patience
    history_val: list[float] = []

    for _epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

        if x_va is not None:
            model.eval()
            with torch.no_grad():
                va_t = torch.tensor(x_va, dtype=torch.float32, device=device)
                logits_va = model(va_t)
                pred_va = logits_va.argmax(dim=1).cpu().numpy()
                val_acc = float((pred_va == y_va).mean())
            history_val.append(val_acc)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = copy.deepcopy(model.state_dict())
                patience_left = patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    metrics: dict = {}
    x_full_scaled = scaler.transform(x)
    full_t = torch.tensor(x_full_scaled, dtype=torch.float32, device=device)
    with torch.no_grad():
        pred_full = model(full_t).argmax(dim=1).cpu().numpy()
    metrics["accuracy_all_scaled"] = float((pred_full == y_idx).mean())

    if x_va is not None:
        metrics["best_val_accuracy"] = float(best_val_acc)
        with torch.no_grad():
            va_t = torch.tensor(x_va, dtype=torch.float32, device=device)
            pred_va = model(va_t).argmax(dim=1).cpu().numpy()
        target_names = [str(classes[i]) for i in sorted(class_to_idx.values())]
        # y_va are indices; map to original labels for report
        y_va_labels = np.array([classes[i] for i in y_va])
        pred_labels = np.array([classes[i] for i in pred_va])
        metrics["classification_report"] = classification_report(
            y_va_labels,
            pred_labels,
            labels=classes,
            target_names=[str(c) for c in classes],
            zero_division=0,
        )
        metrics["confusion_matrix"] = confusion_matrix(
            y_va_labels, pred_labels, labels=classes
        )

    class_names = [str(c) for c in classes]
    return model, scaler, class_names, metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Train KOA classifier (Haralick + MLP)")
    p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Feature CSV (default: koa_features_py.csv, else koa_features.csv with warning)",
    )
    p.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Stratified validation fraction (0 = train on all data, no early stopping)",
    )
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=12, help="Early stopping patience (val-split > 0)")
    p.add_argument("--dropout", type=float, default=0.15, help="Dropout (0 when val-split is 0)")
    p.add_argument(
        "--artifacts",
        type=Path,
        default=ARTIFACTS_DIR,
        help="Directory for model.pt, scaler.joblib, label_classes.json",
    )
    args = p.parse_args()

    csv_path = args.csv.resolve() if args.csv else _resolve_default_csv()
    if not csv_path.is_file():
        raise SystemExit(f"CSV not found: {csv_path}")

    if args.csv and csv_path.name == "koa_features.csv" and (REPO_ROOT / "koa_features_py.csv").is_file():
        print(
            "NOTE: You passed --csv koa_features.csv but koa_features_py.csv exists.\n"
            "      Prefer the Python CSV for consistent web predictions unless you know why not."
        )

    x, y = load_feature_csv(csv_path)
    if x.shape[1] != 16:
        print(f"Warning: expected 16 features, got {x.shape[1]}")

    val_split = None if args.val_split <= 0 else args.val_split
    dropout_used = args.dropout if val_split else 0.0
    model, scaler, class_names, metrics = train(
        x,
        y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_split=val_split,
        patience=args.patience,
        dropout=args.dropout,
    )

    args.artifacts.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_features": x.shape[1],
            "num_classes": len(class_names),
            "dropout": dropout_used,
        },
        args.artifacts / "model.pt",
    )
    joblib.dump(scaler, args.artifacts / "scaler.joblib")
    with open(args.artifacts / "label_classes.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f)

    print("Training done.")
    for k, v in metrics.items():
        if k in ("classification_report", "confusion_matrix"):
            continue
        print(f"  {k}: {v:.4f}")
    if "confusion_matrix" in metrics:
        print("  confusion_matrix (validation, rows=true, cols=pred):")
        print(metrics["confusion_matrix"])
    if "classification_report" in metrics:
        print("  classification_report (validation):")
        print(metrics["classification_report"])
    print(f"Artifacts written to {args.artifacts.resolve()}")


if __name__ == "__main__":
    main()
