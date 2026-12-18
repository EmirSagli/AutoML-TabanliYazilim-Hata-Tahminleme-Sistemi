"""
NASA KC1 Yazilim Hata Tahminleme Veri Seti - EDA ve Veri Sizintisiz On Isleme.

Bu betik:
1. NASA KC1 veri setini OpenML (data_id=1067) uzerinden indirir (veya yerelden okur).
2. Eksik deger, sinif dengesizligi ve tekrarlanan (duplicate) satir analizini yapar.
3. Kesifsel Veri Analizi (EDA) grafiklerini results/figures/ altina kaydeder.
4. Iki farkli bolme (split) uretir:
   - standard_split: Emir'in Colab AutoGluon deneyiyle birebir ayni %80/%20 split
     (elma-elma AutoML karsilastirmasi icin).
   - clean_split: Tekrarlanan satirlar temizlenmis, %64 train / %16 val / %20 test
     seklinde ayrilmis ve SMOTE yalnizca train kumesine uygulanmis sizintisiz split.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROC_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

TARGET_COL = "defects"
RANDOM_STATE = 42


def ensure_dirs() -> None:
    for d in (DATA_RAW_DIR, DATA_PROC_DIR, RESULTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_kc1_dataset() -> pd.DataFrame:
    raw_path = DATA_RAW_DIR / "kc1_raw.csv"
    if raw_path.exists():
        print(f"Yerel ham veri okunuyor: {raw_path}")
        df = pd.read_csv(raw_path)
    else:
        print("NASA KC1 veri seti OpenML (data_id=1067) uzerinden indiriliyor...")
        cohort = fetch_openml(data_id=1067, as_frame=True, parser="auto")
        df = cohort.frame.copy()
        df.to_csv(raw_path, index=False)
        print(f"Ham veri kaydedildi: {raw_path}")

    if "problems" in df.columns and TARGET_COL not in df.columns:
        df = df.rename(columns={"problems": TARGET_COL})

    df[TARGET_COL] = (
        df[TARGET_COL]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "false": 0, "yes": 1, "no": 0, "1": 1, "0": 0})
        .astype(int)
    )
    return df


def impute_with_train_median(
    train_df: pd.DataFrame, *other_dfs: pd.DataFrame
) -> list[pd.DataFrame]:
    """Eksik degerleri yalnizca egitim kumesi medyani ile doldurur (veri sizintisi yok)."""
    feature_cols = [c for c in train_df.columns if c != TARGET_COL]
    medians = train_df[feature_cols].median(numeric_only=True)

    outputs = []
    for frame in (train_df, *other_dfs):
        cleaned = frame.copy()
        cleaned[feature_cols] = cleaned[feature_cols].fillna(medians)
        outputs.append(cleaned)
    return outputs


def generate_eda_plots(
    df_raw: pd.DataFrame,
    df_dedup: pd.DataFrame,
    y_train_smote: pd.Series,
) -> dict:
    sns.set_theme(style="whitegrid", palette="muted")

    # 1. Sinif dagilimi (Ham vs Tekrarsiz vs SMOTE Egitim)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    plot_specs = [
        ("Ham KC1 (n=2109)", df_raw[TARGET_COL].value_counts().sort_index()),
        (f"Tekrarsiz KC1 (n={len(df_dedup)})", df_dedup[TARGET_COL].value_counts().sort_index()),
        (f"SMOTE Egitim (n={len(y_train_smote)})", y_train_smote.value_counts().sort_index()),
    ]
    colors = ["#2b6cb0", "#e53e3e"]
    for ax, (title, counts) in zip(axes, plot_specs):
        bars = ax.bar(["Hatasiz (0)", "Hatali (1)"], [counts.get(0, 0), counts.get(1, 0)], color=colors)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Modul Sayisi")
        total = counts.sum()
        for bar in bars:
            h = bar.get_height()
            pct = (h / total) * 100
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + max(total * 0.015, 5),
                f"{int(h)}\n(%{pct:.1f})",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylim(0, max(counts.values) * 1.22)
    plt.suptitle("NASA KC1 - Sinif Dengesizligi, Tekrar Temizligi ve SMOTE Etkisi", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_class_distribution.png", dpi=200)
    plt.close()

    # 2. Korelasyon isi haritasi
    feature_cols = [c for c in df_raw.columns if c != TARGET_COL]
    corr = df_raw[feature_cols + [TARGET_COL]].corr(numeric_only=True)
    plt.figure(figsize=(13, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="coolwarm",
        center=0,
        annot=False,
        linewidths=0.4,
        cbar_kws={"shrink": 0.8},
    )
    plt.title("NASA KC1 - Yazilim Metrikleri Korelasyon Matrisi", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_correlation_heatmap.png", dpi=200)
    plt.close()

    # 3. En kritik 4 metrigin hatali vs hatasiz dagilimi (log1p olcekli)
    key_metrics = [
        ("loc", "Kod Satir Sayisi (loc)"),
        ("v(g)", "Cevrimsel Karmasiklik v(g)"),
        ("b", "Halstead Hata Tahmini (b)"),
        ("branchCount", "Dallanma Sayisi (branchCount)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    plot_df = df_raw.copy()
    plot_df["Durum"] = plot_df[TARGET_COL].map({0: "Hatasiz (0)", 1: "Hatali (1)"})
    for ax, (col, label) in zip(axes.flat, key_metrics):
        if col in plot_df.columns:
            plot_df[f"{col}_log"] = np.log1p(plot_df[col].clip(lower=0))
            sns.boxplot(
                data=plot_df,
                x="Durum",
                y=f"{col}_log",
                hue="Durum",
                palette={"Hatasiz (0)": "#2b6cb0", "Hatali (1)": "#e53e3e"},
                legend=False,
                ax=ax,
            )
            ax.set_title(label, fontsize=11, fontweight="bold")
            ax.set_xlabel("")
            ax.set_ylabel("log(1 + deger)")
    plt.suptitle("Hatali ve Hatasiz Modullerde Temel Yazilim Metrikleri Dagilimi", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_top_metrics_boxplot.png", dpi=200)
    plt.close()

    # Ozet istatistikler
    dup_count = int(df_raw.duplicated().sum())
    feature_dup_count = int(df_raw.duplicated(subset=feature_cols).sum())
    missing_total = int(df_raw.isnull().sum().sum())
    target_corr = corr[TARGET_COL].drop(TARGET_COL).sort_values(ascending=False)

    summary = {
        "raw_rows": int(len(df_raw)),
        "num_features": len(feature_cols),
        "missing_values": missing_total,
        "exact_duplicate_rows": dup_count,
        "feature_duplicate_rows": feature_dup_count,
        "dedup_rows": int(len(df_dedup)),
        "raw_class_0": int((df_raw[TARGET_COL] == 0).sum()),
        "raw_class_1": int((df_raw[TARGET_COL] == 1).sum()),
        "raw_defect_rate": round(float(df_raw[TARGET_COL].mean()), 4),
        "dedup_class_0": int((df_dedup[TARGET_COL] == 0).sum()),
        "dedup_class_1": int((df_dedup[TARGET_COL] == 1).sum()),
        "dedup_defect_rate": round(float(df_dedup[TARGET_COL].mean()), 4),
        "top_5_target_correlations": {k: round(float(v), 4) for k, v in target_corr.head(5).items()},
    }
    return summary


def main() -> None:
    ensure_dirs()
    df_raw = load_kc1_dataset()
    feature_cols = [c for c in df_raw.columns if c != TARGET_COL]

    # --- 1. STANDART BOLME (AutoGluon Colab deneyiyle elma-elma kiyaslama icin) ---
    std_train_raw, std_test = train_test_split(
        df_raw, test_size=0.2, random_state=RANDOM_STATE, stratify=df_raw[TARGET_COL]
    )
    std_train_raw, std_test = impute_with_train_median(std_train_raw, std_test)

    # Standart egitim icinden gercek dogrulama seti (esik/hiperparametre secimi icin)
    std_tr_sub, std_val_raw = train_test_split(
        std_train_raw, test_size=0.2, random_state=RANDOM_STATE, stratify=std_train_raw[TARGET_COL]
    )

    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(std_train_raw[feature_cols], std_train_raw[TARGET_COL])
    std_train_smote = pd.DataFrame(X_res, columns=feature_cols)
    std_train_smote[TARGET_COL] = y_res

    X_sub_res, y_sub_res = smote.fit_resample(std_tr_sub[feature_cols], std_tr_sub[TARGET_COL])
    std_tr_sub_smote = pd.DataFrame(X_sub_res, columns=feature_cols)
    std_tr_sub_smote[TARGET_COL] = y_sub_res

    std_train_raw.to_csv(DATA_PROC_DIR / "kc1_train_raw.csv", index=False)
    std_train_smote.to_csv(DATA_PROC_DIR / "kc1_train_smote.csv", index=False)
    std_tr_sub.to_csv(DATA_PROC_DIR / "kc1_train_sub_raw.csv", index=False)
    std_tr_sub_smote.to_csv(DATA_PROC_DIR / "kc1_train_sub_smote.csv", index=False)
    std_val_raw.to_csv(DATA_PROC_DIR / "kc1_val_raw.csv", index=False)
    std_test.to_csv(DATA_PROC_DIR / "kc1_test.csv", index=False)

    # --- 2. TEMIZ / SIZINTISIZ BOLME (Duplicate temizlenmis + ayri val) ---
    df_dedup = df_raw.drop_duplicates().reset_index(drop=True)
    clean_train_full, clean_test = train_test_split(
        df_dedup, test_size=0.2, random_state=RANDOM_STATE, stratify=df_dedup[TARGET_COL]
    )
    clean_train_raw, clean_val_raw = train_test_split(
        clean_train_full, test_size=0.2, random_state=RANDOM_STATE, stratify=clean_train_full[TARGET_COL]
    )
    clean_train_raw, clean_val_raw, clean_test = impute_with_train_median(
        clean_train_raw, clean_val_raw, clean_test
    )

    Xc_res, yc_res = smote.fit_resample(clean_train_raw[feature_cols], clean_train_raw[TARGET_COL])
    clean_train_smote = pd.DataFrame(Xc_res, columns=feature_cols)
    clean_train_smote[TARGET_COL] = yc_res

    clean_train_raw.to_csv(DATA_PROC_DIR / "kc1_clean_train_raw.csv", index=False)
    clean_train_smote.to_csv(DATA_PROC_DIR / "kc1_clean_train_smote.csv", index=False)
    clean_val_raw.to_csv(DATA_PROC_DIR / "kc1_clean_val_raw.csv", index=False)
    clean_test.to_csv(DATA_PROC_DIR / "kc1_clean_test.csv", index=False)

    # --- 3. EDA GRAFIKLERI VE OZET RAPOR ---
    eda_summary = generate_eda_plots(df_raw, df_dedup, std_train_smote[TARGET_COL])
    with open(RESULTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2, ensure_ascii=False)

    print("\n=== EDA OZETI ===")
    for k, v in eda_summary.items():
        print(f"  {k}: {v}")
    print(f"\nGrafikler kaydedildi: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
