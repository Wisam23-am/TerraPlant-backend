from typing import Any
from fastapi import APIRouter

from app.services.model_service import model_service

router = APIRouter(prefix="/models", tags=["Models & Evaluation"])


@router.get("/metrics")
def get_model_metrics() -> dict[str, Any]:
    """Mengembalikan metrik evaluasi K-NN, CART, dan profil cluster dari JSON."""
    return model_service.load_metrics()
