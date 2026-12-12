from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Konfigurasi dasar aplikasi FastAPI AgroPredict."""

    APP_NAME: str = "TerraPlant API"
    APP_VERSION: str = "0.1.0"
    API_PREFIX: str = "/api/v1"
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "https://nasthaa.github.io",
    ]

    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
    DATA_DIR: Path = BASE_DIR / "data"


settings = Settings()