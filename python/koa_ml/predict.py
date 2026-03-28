"""Load saved model + scaler; run Haralick + MLP for one image (path or bytes)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch

from koa_ml.haralick_features import haralick_from_bytes, haralick_from_path
from koa_ml.model_def import KOAMLP

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"


class KOAPredictor:
    def __init__(self, artifacts_dir: Path | None = None):
        self._artifacts = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_path = self._artifacts / "model.pt"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Missing {model_path}. Run: cd python && python -m koa_ml.train_model"
            )
        ckpt = torch.load(model_path, map_location=self._device)
        dr = float(ckpt.get("dropout", 0.15))
        self._model = KOAMLP(
            num_features=int(ckpt["num_features"]),
            num_classes=int(ckpt["num_classes"]),
            dropout=dr,
        )
        self._model.load_state_dict(ckpt["state_dict"])
        self._model.to(self._device)
        self._model.eval()
        self._scaler = joblib.load(self._artifacts / "scaler.joblib")
        with open(self._artifacts / "label_classes.json", encoding="utf-8") as f:
            self._classes: list[str] = json.load(f)

    def predict_features(self, features: np.ndarray) -> tuple[str, dict[str, float]]:
        """features shape (1, n_features)."""
        if features.ndim == 1:
            features = features.reshape(1, -1)
        x = self._scaler.transform(features.astype(np.float64))
        x_t = torch.tensor(x, dtype=torch.float32, device=self._device)
        with torch.no_grad():
            logits = self._model(x_t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        idx = int(np.argmax(probs))
        grade = self._classes[idx]
        prob_dict = {self._classes[i]: float(probs[i]) for i in range(len(self._classes))}
        return grade, prob_dict

    def predict_path(self, path: str | Path) -> dict:
        feat = haralick_from_path(str(path))
        grade, probs = self.predict_features(feat)
        return {"grade": grade, "probabilities": probs}

    def predict_bytes(self, data: bytes) -> dict:
        feat = haralick_from_bytes(data)
        grade, probs = self.predict_features(feat)
        return {"grade": grade, "probabilities": probs}


_predictor: KOAPredictor | None = None


def get_predictor(artifacts_dir: Path | None = None) -> KOAPredictor:
    global _predictor
    if _predictor is None:
        _predictor = KOAPredictor(artifacts_dir)
    return _predictor
