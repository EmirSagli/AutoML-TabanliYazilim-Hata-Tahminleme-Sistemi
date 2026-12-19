"""
Model Olasilik Kalibrasyonu Analizi (Reliability Curve, Brier Score, ECE, Log Loss).

SMOTE veya esik optimizasyonu sonrasi uretilen olasiliklarin gercek hata
oranlariyla ne kadar uyumlu oldugunu olcer ("Model %80 risk dediginde gercekten
10 modulden 8'i mi hatali?").

Veri sizintisini onlemek icin:
- Platt (Sigmoid) ve Isotonic kalibrasyon yalnizca gercek dagilimli dogrulama
  kumesi (kc1_val_raw.csv) uzerinde egitilir.
- Degerlendirme ve guvenilirlik grafigi yalnizca test kumesi (kc1_test.csv)
  uzerinde hesaplanir.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PROC_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

TARGET_COL = "defects"


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> float:
    """Expected Calibration Error (ECE) hesaplar (esit genislikli binlerle)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def evaluate_calibration(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    probs = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    return {
        "Yontem": name,
        "Brier Score": round(float(brier_score_loss(y_true, probs)), 4),
        "ECE (8-bin)": round(compute_ece(y_true, probs, n_bins=8), 4),
        "Log Loss": round(float(log_loss(y_true, probs)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_true, probs)), 4),
        "Ort. Tahmin": round(float(np.mean(probs)), 4),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(MODELS_DIR / "best_flaml_model.joblib")
    with open(MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)

    feature_cols: list[str] = meta["feature_cols"]
    val_df = pd.read_csv(DATA_PROC_DIR / "kc1_val_raw.csv")
    test_df = pd.read_csv(DATA_PROC_DIR / "kc1_test.csv")

    X_val, y_val = val_df[feature_cols], val_df[TARGET_COL].values.astype(int)
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL].values.astype(int)

    # 1. Kalibrasyonsuz (Ham) olasiliklar
    prob_raw = model.predict_proba(X_test)[:, 1]

    # 2. Platt Scaling (Sigmoid) - yalnizca gercek dagilimli val_raw uzerinde egitilir
    cal_sigmoid = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
    cal_sigmoid.fit(X_val, y_val)
    prob_sigmoid = cal_sigmoid.predict_proba(X_test)[:, 1]

    # 3. Isotonic Regression - yalnizca gercek dagilimli val_raw uzerinde egitilir
    cal_isotonic = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic")
    cal_isotonic.fit(X_val, y_val)
    prob_isotonic = cal_isotonic.predict_proba(X_test)[:, 1]

    prob_map = {
        "Ham (Kalibrasyonsuz)": prob_raw,
        "Platt (Sigmoid)": prob_sigmoid,
        "Isotonic": prob_isotonic,
    }

    rows = [evaluate_calibration(name, y_test, probs) for name, probs in prob_map.items()]
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(RESULTS_DIR / "calibration_comparison_kc1.csv", index=False)

    best_row = comp_df.sort_values("Brier Score", ascending=True).iloc[0]
    best_name = str(best_row["Yontem"])
    raw_brier = float(comp_df.loc[comp_df["Yontem"] == "Ham (Kalibrasyonsuz)", "Brier Score"].iloc[0])
    best_brier = float(best_row["Brier Score"])
    brier_improvement_pct = ((raw_brier - best_brier) / max(raw_brier, 1e-9)) * 100.0

    # Grafik 11: Reliability Curve + Olasilik Dagilimi
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    colors = {
        "Ham (Kalibrasyonsuz)": "#e53e3e",
        "Platt (Sigmoid)": "#2b6cb0",
        "Isotonic": "#2f855a",
    }

    axes[0].plot([0, 1], [0, 1], "k--", lw=1.4, alpha=0.7, label="Mukemmel Kalibrasyon")
    for name, probs in prob_map.items():
        frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=8, strategy="quantile")
        bs = brier_score_loss(y_test, probs)
        ece = compute_ece(y_test, probs, n_bins=8)
        axes[0].plot(
            mean_pred,
            frac_pos,
            marker="o",
            lw=2.1,
            color=colors[name],
            label=f"{name} (Brier={bs:.3f}, ECE={ece:.3f})",
        )
    axes[0].set_title("Guvenilirlik Egrisi (Reliability Curve - Test Seti)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Ortalama Tahmin Edilen Hata Olasiligi")
    axes[0].set_ylabel("Gercek Hatali Modul Orani")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].legend(loc="upper left", fontsize=8.3)

    best_probs = prob_map[best_name]
    bins = np.linspace(0.0, 1.0, 16)
    axes[1].hist(prob_raw, bins=bins, alpha=0.45, color="#e53e3e", label="Ham (Kalibrasyonsuz)")
    if best_name != "Ham (Kalibrasyonsuz)":
        axes[1].hist(best_probs, bins=bins, alpha=0.55, color=colors[best_name], label=f"En Iyi: {best_name}")
    axes[1].axvline(float(np.mean(y_test)), color="k", linestyle="--", lw=1.4, label=f"Gercek Hata Orani ({np.mean(y_test):.2f})")
    axes[1].set_title("Tahmin Olasilik Dagilimi (Test Seti)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Tahmin Edilen Hata Olasiligi")
    axes[1].set_ylabel("Modul Sayisi")
    axes[1].legend(fontsize=8.3)

    plt.suptitle("NASA KC1 - AutoML Olasilik Kalibrasyonu (Ham vs Platt vs Isotonic)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "11_calibration_curve.png", dpi=200)
    plt.close()

    summary = {
        "true_test_defect_rate": round(float(np.mean(y_test)), 4),
        "best_method": best_name,
        "raw_brier_score": round(raw_brier, 4),
        "best_brier_score": round(best_brier, 4),
        "brier_improvement_pct": round(brier_improvement_pct, 2),
        "results": rows,
    }
    with open(RESULTS_DIR / "calibration_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=== OLASILIK KALIBRASYONU SONUCLARI (TEST SETI) ===")
    print(comp_df.to_string(index=False))
    print(f"\nGercek test hata orani: {np.mean(y_test):.4f}")
    print(f"En iyi yontem: {best_name} | Brier iyilesmesi: %{brier_improvement_pct:.2f}")
    print(f"Grafik kaydedildi: {FIGURES_DIR / '11_calibration_curve.png'}")


if __name__ == "__main__":
    main()
