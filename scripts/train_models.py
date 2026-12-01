"""Skrip training offline untuk model K-NN, CART, dan K-Means AgroPredict.

Jalankan dari direktori AgroPredict-backend:
    python scripts/train_models.py --csv data/Crop_recommendation.csv
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"
MODEL_VERSION = "1.0.0"


def train_and_export(csv_path: Path, artifacts_dir: Path, n_clusters: int = 5, random_state: int = 42) -> None:
    """Melatih K-NN, CART, dan K-Means secara offline lalu menyimpan artefak ke artifacts/."""
    df = pd.read_csv(csv_path)
    missing_cols = [col for col in [*FEATURES, TARGET] if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom berikut tidak ditemukan di CSV: {missing_cols}")

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    # 1. K-NN (metode utama)
    t0 = time.perf_counter()
    knn_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
    ])
    knn_pipeline.fit(X_train, y_train)
    knn_time = round(time.perf_counter() - t0, 4)
    knn_pred = knn_pipeline.predict(X_test)

    # 2. CART (pembanding)
    t0 = time.perf_counter()
    cart_model = DecisionTreeClassifier(random_state=random_state)
    cart_model.fit(X_train, y_train)
    cart_time = round(time.perf_counter() - t0, 4)
    cart_pred = cart_model.predict(X_test)

    # 3. K-Means (segmentasi kondisi lahan)
    kmeans_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")),
    ])
    kmeans_pipeline.fit(X_train)
    train_clusters = kmeans_pipeline.predict(X_train)

    cluster_profiles = {}
    X_train_with_cluster = X_train.copy()
    X_train_with_cluster["cluster"] = train_clusters
    for cid, group in X_train_with_cluster.groupby("cluster"):
        cluster_profiles[str(cid)] = {
            "count": int(len(group)),
            "mean_features": {f: round(float(group[f].mean()), 2) for f in FEATURES},
        }

    # Rentang fitur training untuk deteksi di luar cakupan
    feature_ranges = {
        f: {"min": float(X_train[f].min()), "max": float(X_train[f].max())}
        for f in FEATURES
    }

    # Ringkasan rata-rata dataset untuk Dashboard
    dataset_summary = {
        f: {
            "mean": round(float(df[f].mean()), 2),
            "min": round(float(df[f].min()), 2),
            "max": round(float(df[f].max()), 2),
        }
        for f in FEATURES
    }

    # Feature importance dari CART
    feature_importances = sorted(
        [
            {"feature": f, "importance": round(float(imp), 4)}
            for f, imp in zip(FEATURES, cart_model.feature_importances_)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    labels = sorted(y.unique().tolist())
    metrics = {
        "model_version": MODEL_VERSION,
        "dataset": str(csv_path.name),
        "n_samples": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "labels": labels,
        "dataset_summary": dataset_summary,
        "feature_importances": feature_importances,
        "knn": {
            "accuracy": round(float(accuracy_score(y_test, knn_pred)), 4),
            "macro_f1": round(float(f1_score(y_test, knn_pred, average="macro")), 4),
            "training_time_sec": knn_time,
            "confusion_matrix": confusion_matrix(y_test, knn_pred, labels=labels).tolist(),
            "classification_report": classification_report(y_test, knn_pred, output_dict=True),
        },
        "cart": {
            "accuracy": round(float(accuracy_score(y_test, cart_pred)), 4),
            "macro_f1": round(float(f1_score(y_test, cart_pred, average="macro")), 4),
            "training_time_sec": cart_time,
            "confusion_matrix": confusion_matrix(y_test, cart_pred, labels=labels).tolist(),
            "classification_report": classification_report(y_test, cart_pred, output_dict=True),
        },
        "kmeans": {
            "n_clusters": n_clusters,
            "cluster_profiles": cluster_profiles,
        },
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(knn_pipeline, artifacts_dir / "knn_pipeline.joblib")
    joblib.dump(cart_model, artifacts_dir / "cart_model.joblib")
    joblib.dump(kmeans_pipeline, artifacts_dir / "kmeans_pipeline.joblib")
    (artifacts_dir / "feature_ranges.json").write_text(json.dumps(feature_ranges, indent=2), encoding="utf-8")
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Training selesai. Artefak disimpan ke {artifacts_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training offline model AgroPredict")
    parser.add_argument("--csv", type=Path, default=Path("data/Crop_recommendation.csv"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--clusters", type=int, default=5)
    args = parser.parse_args()
    train_and_export(args.csv, args.artifacts, n_clusters=args.clusters)
