"""Ekspor model scikit-learn di artifacts/ menjadi JSON untuk dijalankan di browser.

Jalankan dari folder utama backend:
    python scripts/export_to_web.py

Hasil (folder web_export/):
    model.json       -> salin ke frontend: public/model.json
    test_cases.json  -> dipakai untuk memverifikasi hasil JavaScript
"""
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
OUT = ROOT / "web_export"
FEATURE_ORDER = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def fail(msg):
    sys.exit(f"[GAGAL] {msg}")


def export_transformer(t):
    if isinstance(t, StandardScaler):
        mean = t.mean_ if t.with_mean else np.zeros(len(t.scale_ if t.with_std else t.mean_))
        scale = t.scale_ if t.with_std else np.ones(len(mean))
        return {"type": "center_scale", "center": mean.tolist(), "scale": scale.tolist()}
    if isinstance(t, RobustScaler):
        center = t.center_ if t.with_centering else np.zeros(len(t.scale_))
        scale = t.scale_ if t.with_scaling else np.ones(len(center))
        return {"type": "center_scale", "center": center.tolist(), "scale": scale.tolist()}
    if isinstance(t, MinMaxScaler):
        return {"type": "affine", "mul": t.scale_.tolist(), "add": t.min_.tolist()}
    fail(f"Transformer {type(t).__name__} belum didukung. Kirim ke Claude.")


def split_pipeline(obj):
    """Pisahkan pipeline menjadi (daftar transformer, estimator akhir)."""
    if isinstance(obj, Pipeline):
        steps = [s for _, s in obj.steps]
        transforms = [export_transformer(s) for s in steps[:-1] if s != "passthrough"]
        return transforms, steps[-1]
    return [], obj


def export_knn(obj):
    transforms, est = split_pipeline(obj)
    if not isinstance(est, KNeighborsClassifier):
        fail(f"Model KNN ternyata {type(est).__name__}.")
    if callable(est.weights):
        fail("weights KNN berupa fungsi, belum didukung.")
    metric = est.effective_metric_
    params = est.effective_metric_params_ or {}
    if metric == "euclidean":
        p = 2.0
    elif metric in ("manhattan", "cityblock", "l1"):
        p = 1.0
    elif metric == "minkowski":
        p = float(params.get("p", est.p))
    else:
        fail(f"Metrik KNN '{metric}' belum didukung.")
    return {
        "transforms": transforms,
        "k": int(est.n_neighbors),
        "weights": est.weights,
        "p": p,
        "classes": [str(c) for c in est.classes_],
        "X": np.asarray(est._fit_X, dtype=float).tolist(),
        "y": np.asarray(est._y, dtype=int).tolist(),
    }


def export_cart(obj):
    transforms, est = split_pipeline(obj)
    if not isinstance(est, DecisionTreeClassifier):
        fail(f"Model CART ternyata {type(est).__name__}.")
    t = est.tree_
    value = t.value[:, 0, :]
    proba = value / value.sum(axis=1, keepdims=True)
    return {
        "transforms": transforms,
        "classes": [str(c) for c in est.classes_],
        "left": t.children_left.tolist(),
        "right": t.children_right.tolist(),
        "feature": t.feature.tolist(),
        "threshold": t.threshold.tolist(),
        "proba": proba.tolist(),
    }


def export_kmeans(obj):
    transforms, est = split_pipeline(obj)
    if not isinstance(est, KMeans):
        fail(f"Model K-Means ternyata {type(est).__name__}.")
    return {"transforms": transforms, "centers": est.cluster_centers_.tolist()}


def build_prediction(classes, probs):
    pairs = sorted(
        [(str(c), float(p)) for c, p in zip(classes, probs) if p > 0],
        key=lambda it: it[1],
        reverse=True,
    )[:3]
    cands = [{"crop": c, "score": round(s, 4)} for c, s in pairs]
    top = cands[0]["crop"] if cands else None
    tie = len(cands) >= 2 and cands[0]["score"] == cands[1]["score"]
    return {"top_crop": top, "candidates": cands, "is_tie": tie}


def make_test_inputs(ranges):
    rng = np.random.default_rng(42)
    rows = []
    csv_path = ROOT / "Crop_recommendation.csv"
    if csv_path.exists():
        with open(csv_path, encoding="utf-8") as f:
            data = list(csv.DictReader(f))
        for r in data[:: max(1, len(data) // 300)]:
            rows.append({k: float(r[k]) for k in FEATURE_ORDER})
    for _ in range(150):
        r = {}
        for k in FEATURE_ORDER:
            lo, hi = ranges[k]["min"], ranges[k]["max"]
            span = hi - lo
            r[k] = float(max(0.0, rng.uniform(lo - 0.1 * span, hi + 0.1 * span)))
        r["ph"] = float(min(r["ph"], 14.0))
        r["humidity"] = float(min(r["humidity"], 100.0))
        rows.append(r)
    return rows


def main():
    knn_m = joblib.load(ART / "knn_pipeline.joblib")
    cart_m = joblib.load(ART / "cart_model.joblib")
    km_m = joblib.load(ART / "kmeans_pipeline.joblib")
    ranges = json.loads((ART / "feature_ranges.json").read_text(encoding="utf-8"))

    model = {
        "model_version": "1.0.0",
        "feature_order": FEATURE_ORDER,
        "feature_ranges": ranges,
        "knn": export_knn(knn_m),
        "cart": export_cart(cart_m),
        "kmeans": export_kmeans(km_m),
    }

    OUT.mkdir(exist_ok=True)
    (OUT / "model.json").write_text(json.dumps(model), encoding="utf-8")

    cases = []
    for inp in make_test_inputs(ranges):
        row = np.array([[inp[f] for f in FEATURE_ORDER]], dtype=float)
        oos = [f for f, b in ranges.items() if inp[f] < b["min"] or inp[f] > b["max"]]
        cases.append({
            "input": inp,
            "expected": {
                "model_version": "1.0.0",
                "out_of_scope": len(oos) > 0,
                "out_of_scope_features": oos,
                "knn": {"model_name": "K-NN", **build_prediction(knn_m.classes_, knn_m.predict_proba(row)[0])},
                "cart": {"model_name": "CART", **build_prediction(cart_m.classes_, cart_m.predict_proba(row)[0])},
                "cluster_id": int(km_m.predict(row)[0]),
            },
        })
    (OUT / "test_cases.json").write_text(json.dumps(cases), encoding="utf-8")

    size = (OUT / "model.json").stat().st_size / 1024
    print(f"Selesai. model.json = {size:.0f} KB, {len(cases)} kasus uji.")
    print(f"Folder: {OUT}")


if __name__ == "__main__":
    main()