import json
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np

from app.core.config import settings
from app.schemas.prediction import (
    CropCandidate,
    MeasurementInput,
    ModelPrediction,
    PredictionResponse,
)

FEATURE_ORDER = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


class ModelService:
    """Mengelola pemuatan artefak model offline, inferensi, dan metadata evaluasi."""

    def __init__(self, artifacts_dir: Path = settings.ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self.knn_pipeline: Any = None
        self.cart_model: Any = None
        self.kmeans_pipeline: Any = None
        self.feature_ranges: dict[str, dict[str, float]] = {}
        self.model_version: str = "1.0.0"
        self.models_loaded: bool = False
        self.load_models()

    def load_models(self) -> None:
        """Memuat artefak model jika tersedia di direktori artifacts/."""
        knn_path = self.artifacts_dir / "knn_pipeline.joblib"
        cart_path = self.artifacts_dir / "cart_model.joblib"
        kmeans_path = self.artifacts_dir / "kmeans_pipeline.joblib"
        ranges_path = self.artifacts_dir / "feature_ranges.json"

        if not (knn_path.exists() and cart_path.exists() and kmeans_path.exists()):
            self.models_loaded = False
            return

        self.knn_pipeline = joblib.load(knn_path)
        self.cart_model = joblib.load(cart_path)
        self.kmeans_pipeline = joblib.load(kmeans_path)
        if ranges_path.exists():
            self.feature_ranges = json.loads(ranges_path.read_text(encoding="utf-8"))
        self.models_loaded = True

    def load_metrics(self) -> dict[str, Any]:
        """Membaca metrik dan metadata eksperimen dari berkas JSON."""
        metrics_path = self.artifacts_dir / "metrics.json"
        if not metrics_path.exists():
            return {
                "status": "not_ready",
                "message": "Berkas metrik eksperimen belum tersedia. Jalankan training offline terlebih dahulu.",
            }
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    def _check_out_of_scope(self, payload: MeasurementInput) -> list[str]:
        """Memeriksa fitur input yang berada di luar rentang data pelatihan."""
        out_of_scope: list[str] = []
        values = payload.model_dump()
        for feat, bounds in self.feature_ranges.items():
            val = values.get(feat)
            if val is not None and (val < bounds["min"] or val > bounds["max"]):
                out_of_scope.append(feat)
        return out_of_scope

    @staticmethod
    def _build_model_prediction(model_name: str, classes: np.ndarray, probs: np.ndarray) -> ModelPrediction:
        """Menyusun maksimal 3 kandidat berskor positif dan mendeteksi hasil seri."""
        pairs = sorted(
            [(str(cls), float(prob)) for cls, prob in zip(classes, probs) if prob > 0],
            key=lambda item: item[1],
            reverse=True,
        )[:3]
        candidates = [CropCandidate(crop=crop, score=round(score, 4)) for crop, score in pairs]
        top_crop: Optional[str] = candidates[0].crop if candidates else None
        is_tie = len(candidates) >= 2 and candidates[0].score == candidates[1].score
        return ModelPrediction(
            model_name=model_name,
            top_crop=top_crop,
            candidates=candidates,
            is_tie=is_tie,
        )

    def predict(self, payload: MeasurementInput) -> PredictionResponse:
        """Menjalankan inferensi K-NN, CART, dan K-Means secara bersamaan."""
        if not self.models_loaded:
            raise RuntimeError("Model belum dimuat.")

        row = np.array([[getattr(payload, feat) for feat in FEATURE_ORDER]], dtype=float)
        knn_probs = self.knn_pipeline.predict_proba(row)[0]
        cart_probs = self.cart_model.predict_proba(row)[0]
        cluster_id = int(self.kmeans_pipeline.predict(row)[0])

        out_of_scope_features = self._check_out_of_scope(payload)

        return PredictionResponse(
            model_version=self.model_version,
            out_of_scope=len(out_of_scope_features) > 0,
            out_of_scope_features=out_of_scope_features,
            knn=self._build_model_prediction("K-NN", self.knn_pipeline.classes_, knn_probs),
            cart=self._build_model_prediction("CART", self.cart_model.classes_, cart_probs),
            cluster_id=cluster_id,
        )


model_service = ModelService()
