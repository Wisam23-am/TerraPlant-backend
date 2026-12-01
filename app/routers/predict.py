from fastapi import APIRouter, HTTPException, status

from app.schemas.prediction import MeasurementInput, PredictionResponse
from app.services.model_service import model_service

router = APIRouter(prefix="/predict", tags=["Prediction"])

SAMPLE_INPUTS = [
    {
        "label": "Contoh Lahan Padi",
        "is_sample": True,
        "features": {
            "N": 90,
            "P": 42,
            "K": 43,
            "ph": 6.5,
            "temperature": 20.88,
            "humidity": 82.0,
            "rainfall": 202.94,
        },
    },
    {
        "label": "Contoh Lahan Jagung",
        "is_sample": True,
        "features": {
            "N": 78,
            "P": 48,
            "K": 22,
            "ph": 6.1,
            "temperature": 23.5,
            "humidity": 65.0,
            "rainfall": 85.0,
        },
    },
]


@router.get("/samples")
def get_sample_inputs() -> dict:
    """Mengembalikan data contoh untuk mode demonstrasi."""
    return {
        "notice": "Data contoh, bukan hasil pemeriksaan lahan Anda.",
        "samples": SAMPLE_INPUTS,
    }


@router.post("", response_model=PredictionResponse)
def predict_crop(payload: MeasurementInput) -> PredictionResponse:
    """Menjalankan prediksi K-NN, CART, dan K-Means dari tujuh fitur input."""
    if not model_service.models_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model belum dimuat. Jalankan training offline dan siapkan artefak model terlebih dahulu.",
        )
    return model_service.predict(payload)
