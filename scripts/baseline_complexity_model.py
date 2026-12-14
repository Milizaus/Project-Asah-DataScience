"""
Baseline model — Klasifikasi Kompleksitas Pesanan (Aneka Furniture, data sintetis).

Aturan anti-leakage yang dipegang:
- Split train/test DULU, preprocessing hanya di-fit pada train (via Pipeline).
- `production_hours_total` = proxy label -> TIDAK dipakai sebagai fitur.
- `delivery_days_actual` dan `is_late` = post-outcome -> TIDAK dipakai sebagai fitur.
- `order_id`, `order_date` = identifier/tanggal -> tidak dipakai.

Jalankan:
    .venv/Scripts/python.exe scripts/baseline_complexity_model.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "order_complexity_dataset.csv"
OUT = ROOT / "models" / "baseline_complexity_metrics.json"

TARGET = "complexity_class"
NUMERIC = [
    "length_cm",
    "width_cm",
    "height_cm",
    "panel_count",
    "quantity",
    "design_revision",
    "delivery_deadline_days",
]
CATEGORICAL = [
    "customer_segment",
    "product_category",
    "product_type",
    "material_type",
    "is_custom",
    "finishing_level",
    "assembly_service_requested",
]
FORBIDDEN = {"production_hours_total", "delivery_days_actual", "is_late", "order_id", "order_date"}


def load() -> pd.DataFrame:
    df = pd.read_csv(CSV)
    # pembersihan minimal: rapikan spasi pada kolom teks (dataset sengaja dibuat "kotor")
    for col in CATEGORICAL:
        if df[col].dtype == object:
            df[col] = df[col].str.strip()
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def main() -> None:
    df = load()
    features = NUMERIC + CATEGORICAL

    assert TARGET not in features, "target bocor ke feature matrix"
    assert not (set(features) & FORBIDDEN), f"kolom terlarang dipakai sebagai fitur: {set(features) & FORBIDDEN}"
    assert df["order_id"].duplicated().sum() == 0, "order_id duplikat -> perlu GroupKFold"

    X = df[features]
    y = df[TARGET]
    print(f"rows={len(df)} features={len(features)}")
    print("distribusi kelas:", y.value_counts().to_dict())
    print("missing per fitur:", {k: int(v) for k, v in X.isna().sum().items() if v})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Dummy (mayoritas)": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=3000),
        "Random Forest": RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1),
    }
    scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro", "roc_auc_ovr": "roc_auc_ovr"}

    results: dict[str, dict] = {}
    print("\n=== CV pada train (5-fold) ===")
    for name, model in models.items():
        pipe = Pipeline([("pre", build_preprocessor()), ("model", model)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        row = {metric: (float(s.mean()), float(s.std())) for metric, s in scores.items() if metric.startswith("test_")}
        results[name] = {"cv": row}
        print(
            f"{name:22s} acc={row['test_accuracy'][0]:.3f}±{row['test_accuracy'][1]:.3f} "
            f"f1={row['test_f1_macro'][0]:.3f}±{row['test_f1_macro'][1]:.3f} "
            f"auc={row['test_roc_auc_ovr'][0]:.3f}±{row['test_roc_auc_ovr'][1]:.3f}"
        )

    print("\n=== Hold-out test (20%) ===")
    for name, model in models.items():
        pipe = Pipeline([("pre", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)
        acc = float(accuracy_score(y_test, pred))
        f1 = float(f1_score(y_test, pred, average="macro"))
        auc = float(roc_auc_score(y_test, proba, multi_class="ovr"))
        results[name]["test"] = {"accuracy": acc, "f1_macro": f1, "roc_auc_ovr": auc}
        print(f"{name:22s} acc={acc:.3f} f1_macro={f1:.3f} auc_ovr={auc:.3f}")
        if name == "Random Forest":
            labels = ["Rendah", "Sedang", "Tinggi"]
            cm = confusion_matrix(y_test, pred, labels=labels)
            print("confusion matrix (baris=aktual, kolom=prediksi), label:", labels)
            print(cm)
            print("\nclassification report:")
            print(classification_report(y_test, pred, digits=3))
            rf = pipe.named_steps["model"]
            names = pipe.named_steps["pre"].get_feature_names_out()
            imp = sorted(zip(names, rf.feature_importances_), key=lambda t: t[1], reverse=True)[:12]
            results["Random Forest"]["top_features"] = [
                {"feature": str(n), "importance": round(float(v), 4)} for n, v in imp
            ]
            print("top-12 fitur penting:")
            for n, v in imp:
                print(f"  {n:55s} {v:.4f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "dataset": str(CSV.relative_to(ROOT)).replace("\\", "/"),
                "n_rows": int(len(df)),
                "features": features,
                "excluded": sorted(FORBIDDEN),
                "test_size": 0.2,
                "cv_folds": 5,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nMetrik disimpan: {OUT}")


if __name__ == "__main__":
    main()
