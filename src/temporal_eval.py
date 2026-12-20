"""
Zaman Tabanli (Temporal) Degerlendirme: Gecmisle Egit, Gelecegi Tahmin Et.

Rastgele %80/%20 bolme, ayni zaman dilimindeki fonksiyonlari egitim ve teste
dagittigi icin gercek kullanimi iyimser olcer. Gercek hayatta bir ekip, BUGUNE
kadar olan veriyle egitip GELECEKTEKI hatalari tahmin eder. Bu betik:

  Egitim : 2019-01-01 snapshot'i, etiket penceresi 2019-2021 (2 yil)
  Test   : 2021-01-01 snapshot'i, etiket penceresi 2021-2023 (2 yil)

Egitim etiketleri test snapshot tarihinde biter -> gelecekten bilgi sizmaz.
Iki senaryo calistirilir:
  1) Havuz: tum projelerin 2019 verisiyle egit, tum projelerin 2021 verisinde test.
  2) Proje ici: her proje icin kendi 2019 verisiyle egit, kendi 2021 verisinde test.

On kosul:
    python src/mine_python_dataset.py --snapshot 2019-01-01 --window-years 2 --out-name python_defects_2019
    python src/mine_python_dataset.py --snapshot 2021-01-01 --window-years 2 --out-name python_defects_2021

Kullanim:
    python src/temporal_eval.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.train_python_defects import (  # noqa: E402
    FEATURE_SETS, RANDOM_STATE, TARGET_COL, fit_and_score,
)

DATASETS = ROOT_DIR / "datasets"
RESULTS_DIR = ROOT_DIR / "results" / "python"
FIGURES_DIR = ROOT_DIR / "results" / "figures"
MIN_DEFECTS = 5


def tag_rows(rows: list[dict], fs_name: str, **extra) -> list[dict]:
    for r in rows:
        if r["Egitim Verisi"] != "-":
            r["Egitim Verisi"] = fs_name
        r.update(extra)
    return rows


def run_pooled(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    all_cols = sorted({c for cols in FEATURE_SETS.values() for c in cols})
    X_tr, X_val, y_tr, y_val = train_test_split(
        train[all_cols], train[TARGET_COL], test_size=0.2, stratify=train[TARGET_COL],
        random_state=RANDOM_STATE)
    for fs_name, cols in FEATURE_SETS.items():
        res, _, _, _ = fit_and_score(X_tr[cols], y_tr, X_val[cols], y_val, test[cols], test[TARGET_COL],
                                     40, fs_name, with_loc=(fs_name.startswith("Kod (")))
        rows += tag_rows(res, fs_name, Senaryo="Havuz 2019 -> 2021")
        print(f"    - havuz / {fs_name}: tamamlandi")
    return pd.DataFrame(rows)


def run_within_project(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    all_cols = sorted({c for cols in FEATURE_SETS.values() for c in cols})
    for proj in sorted(set(train["project"]) & set(test["project"])):
        tr, te = train[train["project"] == proj], test[test["project"] == proj]
        if tr[TARGET_COL].sum() < 2 * MIN_DEFECTS or te[TARGET_COL].sum() < MIN_DEFECTS:
            print(f"    - {proj}: yetersiz hatali ornek (2019: {tr[TARGET_COL].sum()}, "
                  f"2021: {te[TARGET_COL].sum()}), atlandi")
            continue
        X_tr, X_val, y_tr, y_val = train_test_split(
            tr[all_cols], tr[TARGET_COL], test_size=0.25, stratify=tr[TARGET_COL], random_state=RANDOM_STATE)
        for fs_name, cols in FEATURE_SETS.items():
            res, _, _, _ = fit_and_score(
                X_tr[cols], y_tr, X_val[cols], y_val, te[cols], te[TARGET_COL], 10, fs_name,
                models=("LogisticRegression", "LightGBM"), with_loc=(fs_name.startswith("Kod (")))
            rows += tag_rows(res, fs_name, Senaryo="Proje ici 2019 -> 2021", Proje=proj,
                             **{"Test N": int(len(te)), "Test Hatali": int(te[TARGET_COL].sum())})
        print(f"    - {proj}: tamamlandi")
    return pd.DataFrame(rows)


def key(df: pd.DataFrame) -> pd.Series:
    return np.where(df["Egitim Verisi"] == "-", df["Model"], df["Model"] + " | " + df["Egitim Verisi"])


def plot_summary(pooled: pd.DataFrame, within: pd.DataFrame) -> None:
    order = [
        ("Sadece LOC (modelsiz)", "Sadece LOC"),
        ("LogisticRegression | Kod (21 metrik)", "LR - Kod"),
        ("LogisticRegression | Surec (4 metrik)", "LR - Surec"),
        ("LogisticRegression | Kod + Surec (25)", "LR - Kod+Surec"),
        ("LightGBM | Kod + Surec (25)", "LGBM - Kod+Surec"),
    ]
    p = pooled.assign(K=key(pooled)).set_index("K")["ROC-AUC"]
    w = within.assign(K=key(within)).groupby("K")["ROC-AUC"].mean()
    labels = [lab for k, lab in order]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    b1 = ax.bar(x - 0.18, [p.get(k, np.nan) for k, _ in order], 0.36, label="Havuz (tum projeler)", color="#3b6fb6")
    b2 = ax.bar(x + 0.18, [w.get(k, np.nan) for k, _ in order], 0.36, label="Proje ici (ortalama)", color="#2e8b57")
    ax.bar_label(b1, fmt="%.3f", fontsize=8)
    ax.bar_label(b2, fmt="%.3f", fontsize=8)
    ax.axhline(0.5, color="red", ls="--", lw=1)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Zaman Tabanli Degerlendirme: 2019 verisiyle egit -> 2021 hatalarini tahmin et")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "16_temporal_eval.png", dpi=150)
    plt.close()


def main() -> None:
    train = pd.read_csv(DATASETS / "python_defects_2019.csv")
    test = pd.read_csv(DATASETS / "python_defects_2021.csv")
    common = sorted(set(train["project"]) & set(test["project"]))
    train, test = train[train["project"].isin(common)], test[test["project"].isin(common)]
    print(f"[i] Ortak proje: {len(common)} | 2019: {len(train)} fonksiyon (%{100 * train[TARGET_COL].mean():.1f} hatali)"
          f" | 2021: {len(test)} fonksiyon (%{100 * test[TARGET_COL].mean():.1f} hatali)")

    print("[1] Havuz senaryosu...")
    pooled = run_pooled(train, test)
    print("[2] Proje ici senaryo...")
    within = run_within_project(train, test)

    pooled.to_csv(RESULTS_DIR / "temporal_pooled.csv", index=False)
    within.to_csv(RESULTS_DIR / "temporal_within_project.csv", index=False)
    within_summary = within.assign(K=key(within)).groupby("K")[["ROC-AUC", "PR-AUC", "MCC"]].agg(["mean", "std"]).round(4)
    within_summary.to_csv(RESULTS_DIR / "temporal_within_summary.csv")
    plot_summary(pooled, within)

    print("\nHavuz 2019 -> 2021:")
    print(pooled[["Model", "Egitim Verisi", "ROC-AUC", "PR-AUC", "F1-Score", "MCC"]].to_string(index=False))
    print("\nProje ici (ortalama):")
    print(within_summary.to_string())

    summary = {
        "projects": common,
        "n_projects_within": int(within["Proje"].nunique()) if len(within) else 0,
        "train_2019": {"n": int(len(train)), "defect_rate": round(float(train[TARGET_COL].mean()), 4)},
        "test_2021": {"n": int(len(test)), "defect_rate": round(float(test[TARGET_COL].mean()), 4)},
        "pooled": pooled.to_dict(orient="records"),
        "within_mean_roc_auc": within.assign(K=key(within)).groupby("K")["ROC-AUC"].mean().round(4).to_dict(),
        "within_mean_pr_auc": within.assign(K=key(within)).groupby("K")["PR-AUC"].mean().round(4).to_dict(),
    }
    with open(RESULTS_DIR / "temporal_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    print("\n[✓] results/python/temporal_* ve results/figures/16_temporal_eval.png yazildi.")


if __name__ == "__main__":
    main()
