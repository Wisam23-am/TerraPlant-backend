import math
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class MeasurementInput(BaseModel):
    """Input tujuh fitur pengukuran tanah dan iklim sesuai PRD."""

    N: float = Field(..., ge=0, description="Nitrogen tanah (non-negatif)")
    P: float = Field(..., ge=0, description="Fosfor tanah (non-negatif)")
    K: float = Field(..., ge=0, description="Kalium tanah (non-negatif)")
    ph: float = Field(..., ge=0, le=14, description="Keasaman tanah (0 - 14)")
    temperature: float = Field(..., description="Suhu udara dalam derajat Celsius")
    humidity: float = Field(..., ge=0, le=100, description="Kelembapan udara (0 - 100%)")
    rainfall: float = Field(..., ge=0, description="Curah hujan dalam mm (non-negatif)")

    @field_validator("N", "P", "K", "ph", "temperature", "humidity", "rainfall")
    @classmethod
    def must_be_finite(cls, value: float) -> float:
        """Tolak NaN atau nilai tak hingga."""
        if not math.isfinite(value):
            raise ValueError("Nilai harus berupa angka hingga (bukan NaN atau infinity).")
        return value


class CropCandidate(BaseModel):
    """Kandidat tanaman beserta skor dari model."""

    crop: str
    score: float


class ModelPrediction(BaseModel):
    """Hasil prediksi dari satu metode classifier."""

    model_name: str
    top_crop: Optional[str] = None
    candidates: list[CropCandidate] = Field(default_factory=list)
    is_tie: bool = False


class PredictionResponse(BaseModel):
    """Respons prediksi gabungan K-NN, CART, dan K-Means."""

    model_version: str
    out_of_scope: bool = False
    out_of_scope_features: list[str] = Field(default_factory=list)
    knn: ModelPrediction
    cart: ModelPrediction
    cluster_id: Optional[int] = None
