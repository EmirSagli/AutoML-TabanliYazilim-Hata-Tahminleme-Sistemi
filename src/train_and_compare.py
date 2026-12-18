"""
AutoML (FLAML) + Klasik Baseline Modelleri Karsilastirmasi, Esik Optimizasyonu ve SHAP.

Not:
- H2O AutoML yeni surumlerde lisans hatasi (H2O LICENSE ERROR) verdigi icin
  acik kaynakli ve yuksek performansli Microsoft FLAML AutoML eklenmistir.
- Emir'in Colab uzerinde urettigi AutoGluon (Raw & SMOTE) sonuclari ayni test
  bolmesi (random_state=42, %80/%20) uzerinden karsilastirma tablosuna dahil edilir.
- Veri sizintisini onlemek icin SMOTE yalnizca egitim alt kumesine uygulanir;
  FLAML model secimi ve olasilik esigi (threshold) gercek dagilimli dogrulama
  kumesi (val_raw) uzerinden secilir.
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
import shap
from flaml import AutoML
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PROC_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT_DIR / "models"

TARGET_COL = "defects"
RANDOM_STATE = 42


def evaluate_model(
    model_name: str,
    dataset_type: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    note: str = "",
) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Model": model_name,
        "Egitim Verisi": dataset_type,
        "Esik": round(float(threshold), 3),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR-AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "Not": note,
    }


def find_best_f1_threshold(y_val: np.ndarray, y_val_prob: np.ndarray) -> float:
    """Yalnizca dogrulama kumesinde F1 skorunu maksimize eden esigi bulur."""
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_val_prob)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.clip(
        precisions[:-1] + recalls[:-1], 1e-9, None
    )
    if len(thresholds) == 0:
        return 0.5
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def train_flaml(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    time_budget: int = 40,
) -> AutoML:
    automl = AutoML()
    automl.fit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task="classification",
        metric="roc_auc",
        time_budget=time_budget,
        estimator_list=["lgbm", "xgboost", "rf", "extra_tree"],
        seed=RANDOM_STATE,
        n_jobs=4,
        verbose=0,
    )
    return automl


def plot_model_comparison(results_df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    plot_df = results_df.copy()
    plot_df["Etiket"] = plot_df["Model"] + "\n(" + plot_df["Egitim Verisi"] + ")"
    plot_df = plot_df.sort_values("F1-Score", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

    axes[0].barh(plot_df["Etiket"], plot_df["ROC-AUC"], color="#2b6cb0")
    axes[0].set_title("ROC-AUC Karsilastirmasi", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("ROC-AUC")
    axes[0].set_xlim(0.5, 0.95)
    for i, val in enumerate(plot_df["ROC-AUC"]):
        axes[0].text(val + 0.005, i, f"{val:.4f}", va="center", fontsize=8.5)

    axes[1].barh(plot_df["Etiket"], plot_df["F1-Score"], color="#2f855a")
    axes[1].set_title("F1-Score Karsilastirmasi (Hatali Sinif)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("F1-Score")
    axes[1].set_xlim(0.0, 0.75)
    for i, val in enumerate(plot_df["F1-Score"]):
        axes[1].text(val + 0.008, i, f"{val:.4f}", va="center", fontsize=8.5)

    plt.suptitle("NASA KC1 - AutoML (AutoGluon, FLAML) ve Klasik Modeller Karsilastirmasi", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_model_comparison.png", dpi=200)
    plt.close()


def plot_roc_pr_curves(y_test: np.ndarray, prob_map: dict[str, np.ndarray]) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for label, probs in prob_map.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, lw=2, label=f"{label} (AUC={auc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap_val = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, lw=2, label=f"{label} (AP={ap_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0].set_title("ROC Egrisi (Test Seti)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    baseline_pos = float(np.mean(y_test))
    axes[1].axhline(baseline_pos, color="k", linestyle="--", lw=1, alpha=0.6, label=f"Rastgele ({baseline_pos:.2f})")
    axes[1].set_title("Precision-Recall Egrisi (Test Seti)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=8.5)

    plt.suptitle("NASA KC1 - Model Ayirt Edicilik Performansi (ROC & PR)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_roc_pr_curves.png", dpi=200)
    plt.close()


def plot_confusion_matrix(y_test: np.ndarray, y_pred: np.ndarray, title: str) -> None:
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Hatasiz (0)", "Hatali (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_confusion_matrix_best.png", dpi=200)
    plt.close()


def extract_tree_estimator(flaml_automl: AutoML):
    """FLAML sarmalayicisindan TreeExplainer uyumlu ham modeli cikarir."""
    estimator = flaml_automl.model.estimator
    return estimator


def plot_shap_summary(estimator, X_test: pd.DataFrame) -> None:
    explainer = shap.TreeExplainer(estimator)
    shap_vals = explainer.shap_values(X_test)
    # Bazi modellerde (RF/ExtraTrees) [class0, class1] listesi veya (n, f, 2) donebilir
    if isinstance(shap_vals, list):
        shap_pos = shap_vals[1]
    elif shap_vals.ndim == 3:
        shap_pos = shap_vals[:, :, 1]
    else:
        shap_pos = shap_vals

    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(shap_pos, X_test, show=False, max_display=15)
    plt.title("SHAP Ozeti (FLAML En Iyi Model - TreeExplainer)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_shap_summary_flaml.png", dpi=200, bbox_inches="tight")
    plt.close()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Standart split verilerini yukle
    train_sub_raw = pd.read_csv(DATA_PROC_DIR / "kc1_train_sub_raw.csv")
    train_sub_smote = pd.read_csv(DATA_PROC_DIR / "kc1_train_sub_smote.csv")
    val_raw = pd.read_csv(DATA_PROC_DIR / "kc1_val_raw.csv")
    test_df = pd.read_csv(DATA_PROC_DIR / "kc1_test.csv")

    feature_cols = [c for c in test_df.columns if c != TARGET_COL]
    X_val, y_val = val_raw[feature_cols], val_raw[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    results = []
    prob_map: dict[str, np.ndarray] = {}

    # Emir'in Colab AutoGluon (Raw & SMOTE) sonuclari (ayni %80/%20 split)
    results.append({
        "Model": "AutoGluon (Colab)",
        "Egitim Verisi": "Raw",
        "Esik": 0.5,
        "Accuracy": 0.8720,
        "Precision": 0.7037,
        "Recall": 0.2923,
        "F1-Score": 0.4130,
        "ROC-AUC": 0.8263,
        "PR-AUC": np.nan,
        "Not": "Colab 02_eda_preprocessing.ipynb ciktisi",
    })
    results.append({
        "Model": "AutoGluon (Colab)",
        "Egitim Verisi": "SMOTE",
        "Esik": 0.5,
        "Accuracy": 0.8365,
        "Precision": 0.4730,
        "Recall": 0.5385,
        "F1-Score": 0.5036,
        "ROC-AUC": 0.8321,
        "PR-AUC": np.nan,
        "Not": "Colab 02_eda_preprocessing.ipynb ciktisi",
    })

    # 2. FLAML AutoML (Raw & SMOTE - gercek val_raw uzerinde sizintisiz dogrulama!)
    flaml_models = {}
    for ds_name, train_frame in [("Raw", train_sub_raw), ("SMOTE", train_sub_smote)]:
        print(f">>> FLAML AutoML ({ds_name}) egitiliyor (sizintisiz val_raw ile)...")
        X_tr, y_tr = train_frame[feature_cols], train_frame[TARGET_COL]
        automl = train_flaml(X_tr, y_tr, X_val, y_val, time_budget=35)
        val_prob = automl.predict_proba(X_val)[:, 1]
        test_prob = automl.predict_proba(X_test)[:, 1]
        best_thr = find_best_f1_threshold(y_val.values, val_prob)
        val_auc = roc_auc_score(y_val, val_prob)

        best_est = automl.best_estimator
        print(f"    En iyi algoritma: {best_est} | Val ROC-AUC: {val_auc:.4f} | Optimal Esik: {best_thr:.3f}")

        # Varsayilan 0.5 esik sonucu
        results.append(
            evaluate_model(
                "FLAML AutoML",
                ds_name,
                y_test.values,
                test_prob,
                threshold=0.5,
                note=f"best={best_est}, val_auc={val_auc:.4f}",
            )
        )
        # Dogrulama kumesinde optimize edilmis esik sonucu
        results.append(
            evaluate_model(
                "FLAML AutoML (Esik Opt.)",
                ds_name,
                y_test.values,
                test_prob,
                threshold=best_thr,
                note=f"best={best_est}, val_f1_thr={best_thr:.3f}",
            )
        )
        prob_map[f"FLAML ({ds_name})"] = test_prob
        flaml_models[ds_name] = {
            "automl": automl,
            "best_estimator": best_est,
            "val_auc": float(val_auc),
            "test_auc": float(roc_auc_score(y_test, test_prob)),
            "threshold": best_thr,
            "test_prob": test_prob,
        }

    # 3. Klasik Baseline Modelleri (Raw & SMOTE)
    baselines = {
        "LogisticRegression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        ),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=4
        ),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=4,
        ),
        "LightGBM": lambda: LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
            n_jobs=4,
            verbose=-1,
        ),
    }

    for model_name, factory in baselines.items():
        for ds_name, train_frame in [("Raw", train_sub_raw), ("SMOTE", train_sub_smote)]:
            print(f">>> Baseline {model_name} ({ds_name}) egitiliyor...")
            clf = factory()
            clf.fit(train_frame[feature_cols], train_frame[TARGET_COL])
            test_prob = clf.predict_proba(X_test)[:, 1]
            results.append(
                evaluate_model(model_name, ds_name, y_test.values, test_prob, threshold=0.5)
            )
            if ds_name == "Raw":
                prob_map[f"{model_name} (Raw)"] = test_prob

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_DIR / "automl_comparison_kc1.csv", index=False)
    print("\n================ GENEL KARSILASTIRMA TABLOSU ================")
    print(results_df.drop(columns=["Not"]).to_string(index=False))

    # 4. Tekrarsiz (Clean / Deduplicated) Sizintisiz Deney
    print("\n>>> Tekrarsiz (Clean / Deduplicated) KC1 deneyi calistiriliyor...")
    c_tr_raw = pd.read_csv(DATA_PROC_DIR / "kc1_clean_train_raw.csv")
    c_tr_smote = pd.read_csv(DATA_PROC_DIR / "kc1_clean_train_smote.csv")
    c_val = pd.read_csv(DATA_PROC_DIR / "kc1_clean_val_raw.csv")
    c_test = pd.read_csv(DATA_PROC_DIR / "kc1_clean_test.csv")

    clean_results = []
    for ds_name, c_train in [("Clean-Raw", c_tr_raw), ("Clean-SMOTE", c_tr_smote)]:
        c_automl = train_flaml(
            c_train[feature_cols],
            c_train[TARGET_COL],
            c_val[feature_cols],
            c_val[TARGET_COL],
            time_budget=25,
        )
        c_val_prob = c_automl.predict_proba(c_val[feature_cols])[:, 1]
        c_test_prob = c_automl.predict_proba(c_test[feature_cols])[:, 1]
        c_thr = find_best_f1_threshold(c_val[TARGET_COL].values, c_val_prob)
        c_val_auc = roc_auc_score(c_val[TARGET_COL], c_val_prob)
        clean_results.append(
            evaluate_model(
                "FLAML AutoML",
                ds_name,
                c_test[TARGET_COL].values,
                c_test_prob,
                threshold=c_thr,
                note=f"best={c_automl.best_estimator}, val_auc={c_val_auc:.4f}",
            )
        )
    clean_df = pd.DataFrame(clean_results)
    clean_df.to_csv(RESULTS_DIR / "clean_dedup_comparison_kc1.csv", index=False)
    print("\n=== TEKRARSIZ (DEDUPLICATED) SIZINTISIZ SONUCLAR ===")
    print(clean_df.to_string(index=False))

    # 5. En iyi FLAML modelini sec (val_auc'a gore) ve Streamlit icin kaydet
    best_ds = max(flaml_models.keys(), key=lambda k: flaml_models[k]["val_auc"])
    best_pack = flaml_models[best_ds]
    best_estimator = extract_tree_estimator(best_pack["automl"])
    best_thr = best_pack["threshold"]
    best_test_prob = best_pack["test_prob"]
    best_test_pred = (best_test_prob >= best_thr).astype(int)

    # Grafikler
    plot_model_comparison(results_df)
    plot_roc_pr_curves(y_test.values, prob_map)
    plot_confusion_matrix(
        y_test.values,
        best_test_pred,
        f"Confusion Matrix - FLAML ({best_ds}, esik={best_thr:.2f})",
    )
    plot_shap_summary(best_estimator, X_test)

    # Modeli ve metadata'yi kaydet (Streamlit anlik yukleme icin sikistirilmis)
    joblib.dump(best_estimator, MODELS_DIR / "best_flaml_model.joblib", compress=3)

    # Ornek moduller (dusuk, orta, yuksek risk) - gercek test verisinden
    sorted_idx = np.argsort(best_test_prob)
    low_row = X_test.iloc[sorted_idx[5]].to_dict()
    mid_row = X_test.iloc[sorted_idx[len(sorted_idx) // 2]].to_dict()
    high_row = X_test.iloc[sorted_idx[-3]].to_dict()

    feature_stats = {}
    for col in feature_cols:
        feature_stats[col] = {
            "min": float(test_df[col].min()),
            "max": float(test_df[col].max()),
            "median": float(test_df[col].median()),
            "q95": float(test_df[col].quantile(0.95)),
        }

    metadata = {
        "selected_dataset": best_ds,
        "best_estimator": best_pack["best_estimator"],
        "optimal_threshold": round(float(best_thr), 4),
        "val_roc_auc": round(float(best_pack["val_auc"]), 4),
        "test_roc_auc": round(float(best_pack["test_auc"]), 4),
        "test_f1": round(float(f1_score(y_test, best_test_pred)), 4),
        "test_recall": round(float(recall_score(y_test, best_test_pred)), 4),
        "test_precision": round(float(precision_score(y_test, best_test_pred, zero_division=0)), 4),
        "feature_cols": feature_cols,
        "feature_stats": feature_stats,
        "sample_presets": {
            "dusuk_risk": {k: round(float(v), 4) for k, v in low_row.items()},
            "orta_risk": {k: round(float(v), 4) for k, v in mid_row.items()},
            "yuksek_risk": {k: round(float(v), 4) for k, v in high_row.items()},
        },
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\nEn iyi model kaydedildi: {MODELS_DIR / 'best_flaml_model.joblib'}")
    print("Tum grafikler ve CSV sonuclari basariyla olusturuldu.")


if __name__ == "__main__":
    main()
