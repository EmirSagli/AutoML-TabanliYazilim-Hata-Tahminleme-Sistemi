"""
Kendi Urettigimiz Python Hata Veri Seti Uzerinde AutoML Deneyleri.

`src/mine_python_dataset.py` ile GitHub'daki gercek Python projelerinden
uretilen `datasets/python_defects.csv` uzerinde dort deney yapar:

  A) Karma bolme (%80/%20, stratified): FLAML AutoML + klasik baseline'lar +
     "sadece LOC" baseline'i (buyuk fonksiyon = riskli sezgisi). Uc ozellik
     kumesi karsilastirilir: Kod (21 KC1 metrigi), Surec (gecmis degisiklik/
     bug-fix/gelistirici sayisi) ve Kod + Surec.
  B) Projeler arasi (Leave-One-Project-Out): Bir projeyi tamamen disarida
     birakip digerleriyle egitir, hic gorulmemis projede test eder. Ozellik
     kumeleri arasindaki fark Wilcoxon isaretli siralar testiyle sinanir.
  C) NASA KC1 -> Python (sifir atis): KC1'de egitilmis mevcut modelin
     (`models/best_flaml_model.joblib`) Python fonksiyonlarindaki basarisi.
     Canli AST sekmesinin neden Python verisiyle egitilmis modele ihtiyac
     duydugunu sayisal olarak gosterir.
  D) Python -> NASA KC1 (istege bagli): `data/processed/kc1_test.csv` varsa
     (once `python src/eda_and_preprocess.py` calistirilmali) ters yon testi.

Esik secimi her zaman egitim icinden ayrilan dogrulama kumesinde yapilir;
test kumesi yalnizca son olcum icin kullanilir.

Kullanim:
    python src/train_python_defects.py
"""

from __future__ import annotations

import json
import os
import sys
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
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.train_and_compare import evaluate_model, find_best_f1_threshold, train_flaml  # noqa: E402

DATASET = ROOT_DIR / "datasets" / "python_defects.csv"
RESULTS_DIR = ROOT_DIR / "results" / "python"
FIGURES_DIR = ROOT_DIR / "results" / "figures"
MODELS_DIR = ROOT_DIR / "models"
TARGET_COL = "defects"
RANDOM_STATE = 42

CODE_COLS = [
    "loc", "v(g)", "ev(g)", "iv(g)", "n", "v", "l", "d", "i", "e", "b", "t",
    "lOCode", "lOComment", "lOBlank", "locCodeAndComment",
    "uniq_Op", "uniq_Opnd", "total_Op", "total_Opnd", "branchCount",
]
PROCESS_COLS = ["prior_changes", "prior_fixes", "prior_authors", "file_prior_changes"]
FEATURE_SETS = {
    "Kod (21 metrik)": CODE_COLS,
    "Surec (4 metrik)": PROCESS_COLS,
    "Kod + Surec (25)": CODE_COLS + PROCESS_COLS,
}
FEATURE_COLS = CODE_COLS  # KC1 ile ayni ozellik uzayi (canli AST / quality gate modeli)


def baseline_models(pos_weight: float) -> dict:
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, scale_pos_weight=pos_weight,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15, class_weight="balanced",
            random_state=RANDOM_STATE, verbose=-1, n_jobs=-1),
    }


def add_mcc(row: dict, y_true, y_prob, thr: float) -> dict:
    row["MCC"] = round(float(matthews_corrcoef(y_true, (y_prob >= thr).astype(int))), 4)
    return row


def fit_and_score(X_tr, y_tr, X_val, y_val, X_te, y_te, flaml_budget: int, label: str,
                  models: tuple[str, ...] | None = None, with_loc: bool = True):
    """Modelleri egitir; esigi val'de secer, test'te olcer. (sonuclar, olasiliklar, flaml, esik) dondurur."""
    rows, probs = [], {}
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    if with_loc:
        # Sadece LOC: modelsiz, "buyuk fonksiyon daha riskli" sezgisi
        loc_val = X_val["loc"].to_numpy() / max(X_tr["loc"].max(), 1)
        loc_te = X_te["loc"].to_numpy() / max(X_tr["loc"].max(), 1)
        thr = find_best_f1_threshold(y_val, loc_val)
        rows.append(add_mcc(evaluate_model("Sadece LOC (modelsiz)", "-", y_te, loc_te, thr), y_te, loc_te, thr))
        probs["Sadece LOC"] = loc_te

    for name, model in baseline_models(pos_weight).items():
        if models is not None and name not in models:
            continue
        model.fit(X_tr, y_tr)
        p_val, p_te = model.predict_proba(X_val)[:, 1], model.predict_proba(X_te)[:, 1]
        thr = find_best_f1_threshold(y_val, p_val)
        rows.append(add_mcc(evaluate_model(name, label, y_te, p_te, thr), y_te, p_te, thr))
        probs[name] = p_te

    automl = train_flaml(X_tr, y_tr, X_val, y_val, time_budget=flaml_budget)
    p_val, p_te = automl.predict_proba(X_val)[:, 1], automl.predict_proba(X_te)[:, 1]
    thr = find_best_f1_threshold(y_val, p_val)
    rows.append(add_mcc(evaluate_model("FLAML AutoML", label, y_te, p_te, thr,
                                       note=f"best={automl.best_estimator}"), y_te, p_te, thr))
    probs["FLAML AutoML"] = p_te
    return rows, probs, automl, thr


def experiment_mixed_split(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    all_cols = CODE_COLS + PROCESS_COLS
    X, y = df[all_cols], df[TARGET_COL]
    X_trv, X_te, y_trv, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    X_tr, X_val, y_tr, y_val = train_test_split(X_trv, y_trv, test_size=0.2, stratify=y_trv,
                                                random_state=RANDOM_STATE)
    all_rows, extras = [], {}
    for fs_name, cols in FEATURE_SETS.items():
        rows, probs, automl, thr = fit_and_score(
            X_tr[cols], y_tr, X_val[cols], y_val, X_te[cols], y_te, 60, fs_name,
            with_loc=(fs_name == "Kod (21 metrik)"))
        for r in rows:
            if r["Egitim Verisi"] != "-":
                r["Egitim Verisi"] = fs_name
        all_rows.extend(rows)
        extras[fs_name] = {"automl": automl, "thr": thr, "probs": probs}
        print(f"    - {fs_name}: tamamlandi")

    # Canli AST sekmesi / quality gate icin yalnizca KOD metrikli model kaydedilir
    # (yapistirilan bir kod parcasinin commit gecmisi olmadigi icin surec metrigi hesaplanamaz)
    automl, thr = extras["Kod (21 metrik)"]["automl"], extras["Kod (21 metrik)"]["thr"]
    rows = [r for r in all_rows if r["Egitim Verisi"] == "Kod (21 metrik)"]

    joblib.dump(automl.model.estimator, MODELS_DIR / "python_flaml_model.joblib", compress=3)
    best = next(r for r in rows if r["Model"] == "FLAML AutoML")
    meta = {
        "dataset": "datasets/python_defects.csv",
        "best_estimator": automl.best_estimator,
        "optimal_threshold": round(float(thr), 4),
        "test_roc_auc": best["ROC-AUC"], "test_pr_auc": best["PR-AUC"],
        "test_f1": best["F1-Score"], "test_recall": best["Recall"], "test_precision": best["Precision"],
        "feature_cols": FEATURE_COLS,
    }
    with open(MODELS_DIR / "python_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    # Makale icin SHAP: Kod + Surec LightGBM modelinde hangi ozellikler belirleyici?
    plot_shap_combined(X_tr[CODE_COLS + PROCESS_COLS], y_tr, X_te[CODE_COLS + PROCESS_COLS])
    return pd.DataFrame(all_rows), {"y_test": y_te.to_numpy(), "extras": extras}


def experiment_lopo(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for proj in sorted(df["project"].unique()):
        test = df[df["project"] == proj]
        train = df[df["project"] != proj]
        if test[TARGET_COL].sum() < 5:
            print(f"    - {proj}: hatali fonksiyon < 5, LOPO'da atlandi")
            continue
        all_cols = CODE_COLS + PROCESS_COLS
        X_tr, X_val, y_tr, y_val = train_test_split(
            train[all_cols], train[TARGET_COL], test_size=0.2,
            stratify=train[TARGET_COL], random_state=RANDOM_STATE)
        for fs_name, cols in FEATURE_SETS.items():
            res, _, _, _ = fit_and_score(
                X_tr[cols], y_tr, X_val[cols], y_val, test[cols], test[TARGET_COL], 12, fs_name,
                models=("LogisticRegression", "LightGBM"), with_loc=(fs_name == "Kod (21 metrik)"))
            for r in res:
                if r["Egitim Verisi"] != "-":
                    r["Egitim Verisi"] = fs_name
                r["Test Projesi"] = proj
                r["Test N"] = int(len(test))
                r["Test Hatali"] = int(test[TARGET_COL].sum())
            rows.extend(res)
        print(f"    - {proj}: tamamlandi")
    return pd.DataFrame(rows)


def experiment_kc1_to_python(df: pd.DataFrame) -> dict:
    model = joblib.load(MODELS_DIR / "best_flaml_model.joblib")
    with open(MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    X, y = df[meta["feature_cols"]], df[TARGET_COL].to_numpy()
    prob = model.predict_proba(X)[:, 1]
    thr = float(meta["optimal_threshold"])
    row = add_mcc(evaluate_model("KC1 FLAML (sifir atis)", "NASA KC1 -> Python", y, prob, thr), y, prob, thr)
    row["Tahmin Edilen Hatali Orani"] = round(float((prob >= thr).mean()), 4)
    row["Gercek Hatali Orani"] = round(float(y.mean()), 4)
    return row


def experiment_python_to_kc1(df: pd.DataFrame) -> dict | None:
    kc1_test = ROOT_DIR / "data" / "processed" / "kc1_test.csv"
    if not kc1_test.exists():
        print("    - data/processed/kc1_test.csv yok; once `python src/eda_and_preprocess.py` calistirin. Atlandi.")
        return None
    test = pd.read_csv(kc1_test)
    model = joblib.load(MODELS_DIR / "python_flaml_model.joblib")
    with open(MODELS_DIR / "python_model_metadata.json", encoding="utf-8") as f:
        thr = float(json.load(f)["optimal_threshold"])
    prob = model.predict_proba(test[FEATURE_COLS])[:, 1]
    y = test[TARGET_COL].astype(int).to_numpy()
    return add_mcc(evaluate_model("Python FLAML (sifir atis)", "Python -> NASA KC1", y, prob, thr), y, prob, thr)


def dataset_profile(df: pd.DataFrame) -> dict:
    dup_mask = df.duplicated(subset=FEATURE_COLS, keep=False)
    conflict = df[dup_mask].groupby(FEATURE_COLS)[TARGET_COL].nunique()
    per_proj = df.groupby("project")[TARGET_COL].agg(["size", "sum", "mean"]).round(4)
    return {
        "n_functions": int(len(df)),
        "n_projects": int(df["project"].nunique()),
        "n_defective": int(df[TARGET_COL].sum()),
        "defect_rate": round(float(df[TARGET_COL].mean()), 4),
        "exact_duplicate_feature_rows": int(df.duplicated(subset=FEATURE_COLS).sum()),
        "duplicate_ratio": round(float(df.duplicated(subset=FEATURE_COLS).mean()), 4),
        "conflicting_duplicate_groups": int((conflict > 1).sum()),
        "median_loc": float(df["loc"].median()),
        "per_project": {p: {"n": int(r["size"]), "defective": int(r["sum"]), "rate": float(r["mean"])}
                        for p, r in per_proj.iterrows()},
    }


def lopo_key(df: pd.DataFrame) -> pd.Series:
    return np.where(df["Egitim Verisi"] == "-", df["Model"], df["Model"] + " | " + df["Egitim Verisi"])


def plot_lopo(lopo: pd.DataFrame) -> None:
    d = lopo.assign(Key=lopo_key(lopo))
    keep = {
        "Sadece LOC (modelsiz)": "Sadece LOC",
        "FLAML AutoML | Kod (21 metrik)": "FLAML - Kod",
        "FLAML AutoML | Surec (4 metrik)": "FLAML - Surec",
        "FLAML AutoML | Kod + Surec (25)": "FLAML - Kod+Surec",
    }
    d = d[d["Key"].isin(keep)]
    pivot = d.pivot_table(index="Test Projesi", columns="Key", values="ROC-AUC")[list(keep)]
    pivot.columns = list(keep.values())
    ax = pivot.plot(kind="bar", figsize=(13, 5.5), width=0.82,
                    color=["#9e9e9e", "#3b6fb6", "#e08a2c", "#2e8b57"])
    ax.axhline(0.5, color="red", ls="--", lw=1, label="Rastgele (0.5)")
    ax.set_ylabel("ROC-AUC")
    ax.set_xlabel("")
    ax.set_ylim(0.3, 1.0)
    ax.set_title("Projeler Arasi (Leave-One-Project-Out) ROC-AUC: Kod vs Surec Metrikleri")
    ax.legend(ncol=5, fontsize=8, loc="upper left")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "13_python_lopo_auc.png", dpi=150)
    plt.close()


def wilcoxon_tests(lopo: pd.DataFrame) -> list[dict]:
    """Projeler uzerinde eslestirilmis Wilcoxon isaretli siralar testi (FLAML ROC-AUC)."""
    from scipy.stats import wilcoxon

    d = lopo.assign(Key=lopo_key(lopo))
    pivot = d.pivot_table(index="Test Projesi", columns="Key", values="ROC-AUC")
    pairs = [
        ("FLAML AutoML | Kod + Surec (25)", "FLAML AutoML | Kod (21 metrik)"),
        ("FLAML AutoML | Surec (4 metrik)", "FLAML AutoML | Kod (21 metrik)"),
        ("FLAML AutoML | Kod + Surec (25)", "FLAML AutoML | Surec (4 metrik)"),
        ("FLAML AutoML | Kod (21 metrik)", "Sadece LOC (modelsiz)"),
        ("FLAML AutoML | Kod + Surec (25)", "Sadece LOC (modelsiz)"),
    ]
    out = []
    for a, b in pairs:
        diff = pivot[a] - pivot[b]
        stat, p = wilcoxon(pivot[a], pivot[b])
        out.append({"A": a, "B": b, "ortalama_fark_AUC": round(float(diff.mean()), 4),
                    "A_kazandigi_proje": int((diff > 0).sum()), "proje_sayisi": int(len(diff)),
                    "p_degeri": round(float(p), 5)})
    return out


def plot_shap_combined(X_tr: pd.DataFrame, y_tr: pd.Series, X_te: pd.DataFrame) -> None:
    import shap

    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    model = baseline_models(pos_weight)["LightGBM"].fit(X_tr, y_tr)
    sample = X_te.sample(min(1500, len(X_te)), random_state=RANDOM_STATE)
    sv = shap.TreeExplainer(model).shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    plt.figure()
    shap.summary_plot(sv, sample, show=False, max_display=15)
    plt.title("SHAP - Python Hata Tahmini (Kod + Surec, LightGBM)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "14_python_shap_code_process.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_domain_shift(mixed: pd.DataFrame, kc1_row: dict) -> None:
    labels = ["KC1 modeli\n(C/C++ ile egitilmis)", "Python modeli\n(kendi veri setimiz)", "Sadece LOC\n(modelsiz)"]
    flaml = mixed[(mixed["Model"] == "FLAML AutoML") & (mixed["Egitim Verisi"] == "Kod (21 metrik)")].iloc[0]
    loc = mixed[mixed["Model"].str.startswith("Sadece LOC")].iloc[0]
    auc = [kc1_row["ROC-AUC"], flaml["ROC-AUC"], loc["ROC-AUC"]]
    pr = [kc1_row["PR-AUC"], flaml["PR-AUC"], loc["PR-AUC"]]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    b1 = ax.bar(x - 0.18, auc, 0.36, label="ROC-AUC", color="#3b6fb6")
    b2 = ax.bar(x + 0.18, pr, 0.36, label="PR-AUC", color="#e08a2c")
    ax.bar_label(b1, fmt="%.3f", fontsize=9)
    ax.bar_label(b2, fmt="%.3f", fontsize=9)
    ax.axhline(0.5, color="red", ls="--", lw=1)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_title("Python Fonksiyonlarinda Hata Tahmini: Alan Kaymasi (Domain Shift)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "12_python_domain_shift.png", dpi=150)
    plt.close()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATASET)
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    profile = dataset_profile(df)
    print(f"[i] Veri seti: {profile['n_functions']} fonksiyon, {profile['n_projects']} proje, "
          f"hatali orani %{100 * profile['defect_rate']:.1f}, tekrar %{100 * profile['duplicate_ratio']:.1f}")

    print("[A] Karma bolme deneyi...")
    mixed, _ = experiment_mixed_split(df)
    mixed.to_csv(RESULTS_DIR / "python_mixed_comparison.csv", index=False)
    print(mixed[["Model", "Egitim Verisi", "ROC-AUC", "PR-AUC", "F1-Score", "Recall", "MCC"]].to_string(index=False))

    print("[B] Leave-One-Project-Out...")
    lopo = experiment_lopo(df)
    lopo.to_csv(RESULTS_DIR / "python_lopo_results.csv", index=False)
    lopo["Model | Ozellik"] = lopo_key(lopo)
    lopo_summary = lopo.groupby("Model | Ozellik")[["ROC-AUC", "PR-AUC", "F1-Score", "MCC"]].agg(["mean", "std"]).round(4)
    lopo_summary.to_csv(RESULTS_DIR / "python_lopo_summary.csv")
    print(lopo_summary.to_string())
    plot_lopo(lopo)
    tests = wilcoxon_tests(lopo)
    pd.DataFrame(tests).to_csv(RESULTS_DIR / "python_lopo_wilcoxon.csv", index=False)
    print(pd.DataFrame(tests).to_string(index=False))

    print("[C] NASA KC1 modeli -> Python (sifir atis)...")
    kc1_row = experiment_kc1_to_python(df)
    print(kc1_row)
    plot_domain_shift(mixed, kc1_row)

    print("[D] Python modeli -> NASA KC1...")
    rev = experiment_python_to_kc1(df)

    summary = {
        "dataset_profile": profile,
        "mixed_split": mixed.to_dict(orient="records"),
        "lopo_mean_roc_auc": lopo.groupby("Model | Ozellik")["ROC-AUC"].mean().round(4).to_dict(),
        "lopo_mean_pr_auc": lopo.groupby("Model | Ozellik")["PR-AUC"].mean().round(4).to_dict(),
        "lopo_mean_mcc": lopo.groupby("Model | Ozellik")["MCC"].mean().round(4).to_dict(),
        "lopo_wilcoxon": tests,
        "kc1_to_python": kc1_row,
        "python_to_kc1": rev,
    }
    with open(RESULTS_DIR / "python_experiments_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    print("\n[✓] Sonuclar results/python/ ve results/figures/12-14 altina yazildi.")


if __name__ == "__main__":
    main()
