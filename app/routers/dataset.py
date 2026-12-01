import math
from typing import Any, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, status

from app.core.config import settings

router = APIRouter(prefix="/dataset", tags=["Dataset & EDA"])


@router.get("")
def get_dataset_rows(
    page: int = Query(1, ge=1),
    limit: int = Query(10, ge=0, le=10000),
    crop: Optional[str] = Query(None),
) -> dict[str, Any]:
    """Mengembalikan baris dataset CSV secara terpaginasi untuk halaman Dataset dan EDA."""
    csv_path = settings.BASE_DIR / "Crop_recommendation.csv"
    if not csv_path.exists():
        csv_path = settings.DATA_DIR / "Crop_recommendation.csv"
    if not csv_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Berkas dataset Crop_recommendation.csv tidak ditemukan.",
        )

    df = pd.read_csv(csv_path)
    crops = sorted(df["label"].unique().tolist())

    if crop:
        df = df[df["label"].str.lower() == crop.lower()]

    total = int(len(df))
    if limit == 0:
        total_pages = 1
        start = 0
        end = total
    else:
        total_pages = max(1, math.ceil(total / limit))
        start = (page - 1) * limit
        end = start + limit

    rows = []
    for idx, row in df.iloc[start:end].iterrows():
        rows.append({
            "id": f"#AGR-{int(idx) + 1:03d}",
            "N": float(row["N"]),
            "P": float(row["P"]),
            "K": float(row["K"]),
            "temperature": round(float(row["temperature"]), 2),
            "humidity": round(float(row["humidity"]), 2),
            "ph": round(float(row["ph"]), 2),
            "rainfall": round(float(row["rainfall"]), 2),
            "label": str(row["label"]),
        })

    return {
        "page": page,
        "limit": limit,
        "total": total,
        "total_pages": total_pages,
        "crops": crops,
        "rows": rows,
    }
