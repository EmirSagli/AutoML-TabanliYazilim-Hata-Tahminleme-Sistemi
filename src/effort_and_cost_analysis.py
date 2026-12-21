"""
Effort-Aware (PofB@20, Popt) ve Maliyet Duyarli (Cost-Sensitive) Karar Analizi.

Yazilim hata tahminleme literaturundeki (Kamei vd., Mende & Koschke) iki kritik
is degeri metrigini hesaplar:
1. Effort-Aware (Efor Duyarli): Kod satirlarinin (LOC) yalnizca %20'sini
   inceleyerek toplam hatalarin yuzde kacini yakaliyoruz? (PofB@20 ve Popt)
2. Cost-Sensitive (Maliyet Duyarli): Hata kacirma maliyeti (FN) vs gereksiz
   inceleme maliyeti (FP) oranina gore en dusuk maliyetli karar esigi ve
   beklenen maliyet tasarrufu.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PROC_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

TARGET_COL = "defects"


def compute_effort_curve(
    loc: np.ndarray,
    y_true: np.ndarray,
    score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Verilen oncelik skoruna gore modulleri siralar ve kumuatif (%LOC, %Hata) egrisini dondurur.
    Ayrica PofB@20 (LOC'un %20'sinde yakalanan hata orani) ve alan (AUC_effort) doner.
    """
    order = np.argsort(-score)
    loc_sorted = np.clip(loc[order].astype(float), 1.0, None)
    y_sorted = y_true[order].astype(float)

    cum_loc = np.concatenate([[0.0], np.cumsum(loc_sorted) / np.sum(loc_sorted)])
    total_bugs = max(float(np.sum(y_sorted)), 1.0)
    cum_bugs = np.concatenate([[0.0], np.cumsum(y_sorted) / total_bugs])

    pofb_20 = float(np.interp(0.20, cum_loc, cum_bugs))
    auc_effort = float(np.trapezoid(cum_bugs, cum_loc))
    return cum_loc, cum_bugs, pofb_20, auc_effort


def compute_popt(loc: np.ndarray, y_true: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """PofB@20 ve normalize Popt skorunu hesaplar (1.0 = ideal oracle)."""
    _, _, pofb_20, auc_model = compute_effort_curve(loc, y_true, score)
    # Ideal (Oracle): once kucuk LOC'lu hatali moduller
    oracle_score = y_true / np.clip(loc, 1.0, None)
    _, _, _, auc_opt = compute_effort_curve(loc, y_true, oracle_score)
    # En kotu (Worst): once hatasiz ve buyuk LOC'lu moduller
    worst_score = -(y_true + 1e-6) / np.clip(loc, 1.0, None)
    _, _, _, auc_worst = compute_effort_curve(loc, y_true, worst_score)

    denom = max(auc_opt - auc_worst, 1e-9)
    popt = 1.0 - ((auc_opt - auc_model) / denom)
    return pofb_20, float(popt)


def evaluate_cost_at_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
) -> dict:
    """FN/FP maliyet oranina gore olasi tum karar sonuclarini tarar."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.ndim != 1 or y_prob.ndim != 1 or len(y_true) != len(y_prob):
        raise ValueError("y_true ve y_prob ayni uzunlukta tek boyutlu diziler olmalidir.")
    if len(y_true) == 0:
        raise ValueError("Maliyet analizi icin en az bir ornek gereklidir.")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true yalnizca 0 ve 1 degerlerini icermelidir.")
    if not np.isfinite(y_prob).all() or np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError("y_prob sonlu ve 0 ile 1 arasinda olmalidir.")
    if not np.isfinite(cost_fn) or not np.isfinite(cost_fp) or cost_fn < 0 or cost_fp < 0:
        raise ValueError("FN ve FP maliyetleri sonlu, sifir veya pozitif olmalidir.")

    # Esik degisiklikleri yalnizca bir olasilik degerinde yeni karar olusturur.
    # Uc esikler tum ornekleri inceleme ve hicbirini incelememe durumlarini kapsar.
    thresholds = np.unique(np.concatenate((
        [0.0],
        y_prob,
        [np.nextafter(float(np.max(y_prob)), np.inf)],
    )))
    costs = []
    recalls = []
    review_rates = []

    for thr in thresholds:
        preds = (y_prob >= thr).astype(int)
        fn = int(np.sum((y_true == 1) & (preds == 0)))
        fp = int(np.sum((y_true == 0) & (preds == 1)))
        tp = int(np.sum((y_true == 1) & (preds == 1)))
        # Incelenen tum pozitif tahminler inceleme maliyeti (cost_fp), kacirilanlar FN maliyeti
        total_cost = (fn * cost_fn) + ((fp + tp) * cost_fp)
        costs.append(float(total_cost))
        recalls.append(float(tp / max(np.sum(y_true == 1), 1)))
        review_rates.append(float((fp + tp) / len(y_true)))

    best_idx = int(np.argmin(costs))
    best_thr = float(thresholds[best_idx])
    best_cost = float(costs[best_idx])

    cost_no_review = float(np.sum(y_true == 1) * cost_fn)
    cost_review_all = float(len(y_true) * cost_fp)
    best_baseline_cost = min(cost_no_review, cost_review_all)

    savings_vs_no_review = (1.0 - best_cost / max(cost_no_review, 1e-9)) * 100.0
    savings_vs_review_all = (1.0 - best_cost / max(cost_review_all, 1e-9)) * 100.0
    savings_vs_best_naive = (1.0 - best_cost / max(best_baseline_cost, 1e-9)) * 100.0

    return {
        "cost_fn": float(cost_fn),
        "cost_fp": float(cost_fp),
        "optimal_threshold": best_thr,
        "optimal_cost": round(best_cost, 2),
        "recall_at_opt": round(recalls[best_idx], 4),
        "review_rate_at_opt": round(review_rates[best_idx], 4),
        "cost_no_review": round(cost_no_review, 2),
        "cost_review_all": round(cost_review_all, 2),
        "savings_vs_no_review_pct": round(savings_vs_no_review, 2),
        "savings_vs_review_all_pct": round(savings_vs_review_all, 2),
        "savings_vs_best_naive_pct": round(savings_vs_best_naive, 2),
        "thresholds": thresholds.tolist(),
        "costs": costs,
    }


def main() -> None:
    model = joblib.load(MODELS_DIR / "best_flaml_model.joblib")
    with open(MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)

    feature_cols: list[str] = meta["feature_cols"]
    test_df = pd.read_csv(DATA_PROC_DIR / "kc1_test.csv")
    X_test = test_df[feature_cols]
    y_test = test_df[TARGET_COL].values.astype(int)
    loc_test = test_df["loc"].values.astype(float)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Streamlit cevrimdisi simulator icin hafif test tahmin tablosunu kaydet
    pred_df = pd.DataFrame({
        "loc": loc_test,
        "y_true": y_test,
        "y_prob": np.round(y_prob, 6),
    })
    pred_df.to_csv(RESULTS_DIR / "test_predictions_kc1.csv", index=False)

    # 1. Effort-Aware Analizi (Risk Olasiligi vs Risk Yogunlugu = prob / loc)
    density_score = y_prob / np.clip(loc_test, 1.0, None)
    oracle_score = y_test / np.clip(loc_test, 1.0, None)

    cum_loc_prob, cum_bugs_prob, pofb20_prob, _ = compute_effort_curve(loc_test, y_test, y_prob)
    cum_loc_dens, cum_bugs_dens, pofb20_dens, _ = compute_effort_curve(loc_test, y_test, density_score)
    cum_loc_opt, cum_bugs_opt, pofb20_opt, _ = compute_effort_curve(loc_test, y_test, oracle_score)

    _, popt_prob = compute_popt(loc_test, y_test, y_prob)
    _, popt_dens = compute_popt(loc_test, y_test, density_score)

    # Grafik 09: Effort-Aware PofB@20
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8.5, 5.5))
    plt.plot(cum_loc_opt * 100, cum_bugs_opt * 100, "k--", lw=1.6, alpha=0.7, label=f"Ideal Oracle (PofB@20=%{pofb20_opt*100:.1f})")
    plt.plot(cum_loc_dens * 100, cum_bugs_dens * 100, color="#2f855a", lw=2.4, label=f"AutoML Risk Yogunlugu (PofB@20=%{pofb20_dens*100:.1f}, Popt={popt_dens:.3f})")
    plt.plot(cum_loc_prob * 100, cum_bugs_prob * 100, color="#2b6cb0", lw=2.2, label=f"AutoML Olasilik Siralamasi (PofB@20=%{pofb20_prob*100:.1f}, Popt={popt_prob:.3f})")
    plt.plot([0, 100], [0, 100], color="#a0aec0", linestyle=":", lw=1.5, label="Rastgele Siralama (PofB@20=%20.0)")
    plt.axvline(20, color="#e53e3e", linestyle="--", lw=1.3, alpha=0.8)
    plt.scatter([20, 20], [pofb20_dens * 100, pofb20_prob * 100], color=["#2f855a", "#2b6cb0"], zorder=5, s=55)
    plt.title("Effort-Aware Hata Tahminleme (Kodun %20'sini Inceleyerek Yakalanan Hata)", fontsize=11.5, fontweight="bold")
    plt.xlabel("Incelenen Toplam Kod Satiri Orani (% LOC Eforu)")
    plt.ylabel("Yakalanan Toplam Hata Orani (% Bugs)")
    plt.legend(loc="lower right", fontsize=8.8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "09_effort_aware_pofb20.png", dpi=200)
    plt.close()

    # 2. Maliyet Duyarli Analiz (Farkli FN:FP Oranlari)
    ratios = [3.0, 5.0, 10.0, 15.0]
    cost_scenarios = []
    for r in ratios:
        res = evaluate_cost_at_thresholds(y_test, y_prob, cost_fn=r, cost_fp=1.0)
        cost_scenarios.append({k: v for k, v in res.items() if k not in ("thresholds", "costs")})

    # Grafik 10: 10:1 Senaryosu Maliyet Egrisi
    res_10 = evaluate_cost_at_thresholds(y_test, y_prob, cost_fn=10.0, cost_fp=1.0)
    plt.figure(figsize=(8.5, 5))
    plt.plot(res_10["thresholds"], res_10["costs"], color="#2b6cb0", lw=2.3, label="AutoML Toplam Maliyet")
    plt.axhline(res_10["cost_no_review"], color="#e53e3e", linestyle="--", lw=1.5, label=f"Hic Inceleme Yapma ({res_10['cost_no_review']:.0f})")
    plt.axhline(res_10["cost_review_all"], color="#dd6b20", linestyle=":", lw=1.5, label=f"Her Modulu Incele ({res_10['cost_review_all']:.0f})")
    plt.axvline(res_10["optimal_threshold"], color="#2f855a", linestyle="--", lw=1.5, label=f"Optimal Esik={res_10['optimal_threshold']:.2f} (Tasarruf: %{res_10['savings_vs_best_naive_pct']:.1f})")
    plt.scatter([res_10["optimal_threshold"]], [res_10["optimal_cost"]], color="#2f855a", s=65, zorder=5)
    plt.title("Maliyet Duyarli Esik Optimizasyonu (FN:FP Maliyet Orani = 10:1)", fontsize=12, fontweight="bold")
    plt.xlabel("Karar Esigi (Threshold)")
    plt.ylabel("Beklenen Toplam Maliyet (Birim)")
    plt.legend(fontsize=8.8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "10_cost_sensitive_savings.png", dpi=200)
    plt.close()

    summary = {
        "pofb20_probability_ranking": round(pofb20_prob, 4),
        "pofb20_risk_density_ranking": round(pofb20_dens, 4),
        "pofb20_oracle": round(pofb20_opt, 4),
        "popt_probability_ranking": round(popt_prob, 4),
        "popt_risk_density_ranking": round(popt_dens, 4),
        "cost_scenarios": cost_scenarios,
    }
    with open(RESULTS_DIR / "effort_cost_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=== EFFORT-AWARE (PofB@20 & Popt) SONUCLARI ===")
    print(f"  AutoML Olasilik Siralamasi -> PofB@20: %{pofb20_prob*100:.1f} | Popt: {popt_prob:.4f}")
    print(f"  AutoML Risk Yogunlugu      -> PofB@20: %{pofb20_dens*100:.1f} | Popt: {popt_dens:.4f}")
    print("\n=== MALIYET DUYARLI SENARYOLAR ===")
    print(pd.DataFrame(cost_scenarios).to_string(index=False))


if __name__ == "__main__":
    main()
