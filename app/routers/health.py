from fastapi import APIRouter

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Memeriksa status layanan backend."""
    return {"status": "ok"}
