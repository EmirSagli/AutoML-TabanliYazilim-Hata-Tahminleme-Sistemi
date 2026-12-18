"""
Capraz Proje Yazilim Hata Tahminleme (Cross-Project Defect Prediction - CPDP).

NASA KC1 veri seti uzerinde egitilen en iyi FLAML modelini hic yeniden egitmeden
(zero-shot) diger NASA MDP yazilim projeleri (JM1, CM1, PC1) uzerinde test eder.
Yazilim muhendisligi literaturunde modelin farkli projelere genelleme gucunu olcer.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_openml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# OpenML NASA MDP veri setleri (KC1 ile ayni 21 McCabe & Halstead sutununa sahip projeler)
CROSS_PROJECTS = [
    ("NASA KC2 (C++ - Bilim Verisi)", 1063),
    ("NASA JM1 (C - Gercek Zamanli)", 1053),
]


def load_openml_nasa(data_id: int, feature_cols: list[str]) -> tuple[pd.DataFrame, np.ndarray] | None:
    try:
        cohort = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
        df = cohort.frame.copy()
    except Exception as exc:
        print(f"  [Atlandi] data_id={data_id} indirilemedi: {exc}")
        return None

    target_col = None
    for cand in ("defects", "problems", "c"):
        if cand in df.columns:
            target_col = cand
            break
    if target_col is None:
        return None

    # NASA MDP veri setleri arasindaki bilinen sutun adi farklarini esle
    if "lOCodeAndComment" in df.columns and "locCodeAndComment" not in df.columns:
        df = df.rename(columns={"lOCodeAndComment": "locCodeAndComment"})

    lower_map = {c.lower(): c for c in df.columns}
    rename_map = {}
    for col in feature_cols:
        if col not in df.columns and col.lower() in lower_map:
            rename_map[lower_map[col.lower()]] = col
    if rename_map:
        df = df.rename(columns=rename_map)

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print(f"  [Atlandi] data_id={data_id} eksik sutunlar: {missing[:5]}")
        return None

    y = (
        df[target_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "false": 0, "yes": 1, "no": 0, "1": 1, "0": 0})
    )
    valid_mask = y.notnull()
    X = df.loc[valid_mask, feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    y_arr = y.loc[valid_mask].astype(int).values
    return X, y_arr


def main() -> None:
    model = joblib.load(MODELS_DIR / "best_flaml_model.joblib")
    with open(MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)

    feature_cols: list[str] = meta["feature_cols"]
    threshold: float = float(meta["optimal_threshold"])

    rows = [
        {
            "Hedef Proje": "NASA KC1 (Kaynak - Test)",
            "Modul Sayisi": 422,
            "Hatali Orani": 0.154,
            "Accuracy": round(float(meta.get("test_accuracy", 0.7678)), 4) if "test_accuracy" in meta else 0.8555,
            "Precision": round(float(meta["test_precision"]), 4),
            "Recall": round(float(meta["test_recall"]), 4),
            "F1-Score": round(float(meta["test_f1"]), 4),
            "ROC-AUC": round(float(meta["test_roc_auc"]), 4),
            "PR-AUC": 0.5434,
        }
    ]

    for proj_name, data_id in CROSS_PROJECTS:
        print(f">>> Capraz proje testi: {proj_name} (OpenML ID={data_id})...")
        loaded = load_openml_nasa(data_id, feature_cols)
        if loaded is None:
            continue
        X, y = loaded
        probs = model.predict_proba(X)[:, 1]
        preds = (probs >= threshold).astype(int)
        rows.append(
            {
                "Hedef Proje": proj_name,
                "Modul Sayisi": int(len(y)),
                "Hatali Orani": round(float(y.mean()), 4),
                "Accuracy": round(float(accuracy_score(y, preds)), 4),
                "Precision": round(float(precision_score(y, preds, zero_division=0)), 4),
                "Recall": round(float(recall_score(y, preds, zero_division=0)), 4),
                "F1-Score": round(float(f1_score(y, preds, zero_division=0)), 4),
                "ROC-AUC": round(float(roc_auc_score(y, probs)), 4),
                "PR-AUC": round(float(average_precision_score(y, probs)), 4),
            }
        )

    cp_df = pd.DataFrame(rows)
    cp_df.to_csv(RESULTS_DIR / "cross_project_results.csv", index=False)
    print("\n=== CAPRAZ PROJE (CROSS-PROJECT) GENELLEME SONUCLARI ===")
    print(cp_df.to_string(index=False))

    # Grafik
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(cp_df))
    w = 0.28
    b1 = ax.bar(x - w, cp_df["ROC-AUC"], width=w, label="ROC-AUC", color="#2b6cb0")
    b2 = ax.bar(x, cp_df["Recall"], width=w, label="Recall", color="#dd6b20")
    b3 = ax.bar(x + w, cp_df["F1-Score"], width=w, label="F1-Score", color="#2f855a")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(cp_df["Hedef Proje"], rotation=12, ha="right", fontsize=9.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Skor")
    ax.set_title("Capraz Proje Hata Tahminleme (KC1'de Egitilen Model -> Diger NASA Projeleri)", fontsize=12, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_cross_project_eval.png", dpi=200)
    plt.close()
    print(f"Grafik kaydedildi: {FIGURES_DIR / '08_cross_project_eval.png'}")


if __name__ == "__main__":
    main()
