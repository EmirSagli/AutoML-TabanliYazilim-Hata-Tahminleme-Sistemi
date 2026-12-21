"""
AutoML Tabanli Yazilim Hata Tahminleme Sistemi - Streamlit Web Uygulamasi.

Calistirmak icin:
    streamlit run app.py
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
import shap
import streamlit as st

from src.code_metrics import extract_kc1_metrics, generate_refactoring_advice
from src.effort_and_cost_analysis import evaluate_cost_at_thresholds


ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

METRIC_DESCRIPTIONS = {
    "loc": "Toplam Kod Satiri (LOC)",
    "v(g)": "McCabe Cevrimsel Karmasiklik v(g)",
    "ev(g)": "McCabe Temel Karmasiklik ev(g)",
    "iv(g)": "McCabe Tasarim Karmasikligi iv(g)",
    "n": "Halstead Toplam Operator + Operand (n)",
    "v": "Halstead Hacim (V)",
    "l": "Halstead Program Uzunlugu (L)",
    "d": "Halstead Zorluk (D)",
    "i": "Halstead Zeka / Icerik (I)",
    "e": "Halstead Efor (E)",
    "b": "Halstead Tahmini Hata Sayisi (B)",
    "t": "Halstead Zaman Tahmini (T)",
    "lOCode": "Yalnizca Kod Satirlari (lOCode)",
    "lOComment": "Yorum Satirlari (lOComment)",
    "lOBlank": "Bos Satirlar (lOBlank)",
    "locCodeAndComment": "Kod + Yorum Satirlari",
    "uniq_Op": "Benzersiz Operator Sayisi",
    "uniq_Opnd": "Benzersiz Operand Sayisi",
    "total_Op": "Toplam Operator Sayisi",
    "total_Opnd": "Toplam Operand Sayisi",
    "branchCount": "Akis Grafi Dallanma Sayisi",
}

PRIMARY_METRICS = ["loc", "v(g)", "b", "branchCount", "uniq_Opnd", "total_Opnd", "i", "d", "lOCode", "lOComment"]


@st.cache_resource
def load_model_and_metadata():
    model_path = MODELS_DIR / "best_flaml_model.joblib"
    meta_path = MODELS_DIR / "model_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        return None, None
    model = joblib.load(model_path)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


@st.cache_resource
def load_python_model_and_metadata():
    model_path = MODELS_DIR / "python_flaml_model.joblib"
    meta_path = MODELS_DIR / "python_model_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        return None, None
    model = joblib.load(model_path)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)


def compute_single_shap(explainer, row_df: pd.DataFrame) -> np.ndarray:
    shap_vals = explainer.shap_values(row_df)
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1])[0]
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        return arr[0, :, 1]
    return arr[0]


def render_single_shap_bar(feature_names: list[str], shap_vec: np.ndarray):
    s = pd.Series(shap_vec, index=feature_names)
    top_idx = s.abs().sort_values(ascending=False).head(10).index
    top_s = s.loc[top_idx].sort_values()

    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = ["#e53e3e" if v > 0 else "#2b6cb0" for v in top_s.values]
    ax.barh(top_s.index, top_s.values, color=colors)
    ax.axvline(0, color="#4a5568", linewidth=1)
    ax.set_title("Bu Modul Icin En Etkili 10 Metrik (SHAP Katkisi)", fontsize=11, fontweight="bold")
    ax.set_xlabel("SHAP Degeri (+ Hata Riskini Artirir | - Riski Azaltir)")
    plt.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="AutoML Yazilim Hata Tahminleme Sistemi",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ AutoML Tabanli Yazilim Hata Tahminleme Sistemi")
    st.caption(
        "NASA KC1 yazilim metrikleri uzerinde AutoML (AutoGluon & FLAML), sinif dengesizligi (SMOTE + Esik Optimizasyonu) "
        "ve aciklanabilir yapay zeka (SHAP) destekli hata risk analiz platformu."
    )

    model, meta = load_model_and_metadata()
    code_model, code_meta = load_python_model_and_metadata()
    if model is None or meta is None:
        st.error(
            "Egitilmis model bulunamadi (`models/best_flaml_model.joblib`). "
            "Lutfen once `python src/eda_and_preprocess.py` ve `python src/train_and_compare.py` betiklerini calistirin."
        )
        return

    feature_cols: list[str] = meta["feature_cols"]
    default_thr: float = float(meta["optimal_threshold"])
    code_feature_cols: list[str] = code_meta["feature_cols"] if code_meta else []
    code_default_thr: float = float(code_meta["optimal_threshold"]) if code_meta else 0.1665

    with st.sidebar:
        st.header("Model Ozeti")
        st.metric("Aktif Model", f"FLAML ({meta['best_estimator']})")
        st.metric("Test ROC-AUC", f"{meta['test_roc_auc']:.4f}")
        st.metric("Test F1-Score", f"{meta['test_f1']:.4f}")
        st.metric("Test Recall", f"{meta['test_recall']:.4f}")
        st.divider()
        threshold = st.slider(
            "Karar Esigi (Threshold)",
            min_value=0.05,
            max_value=0.95,
            value=round(default_thr, 2),
            step=0.01,
            help="Varsayilan deger, dogrulama kumesinde F1 skorunu maksimize eden esiktir.",
        )
        st.info(
            f"Onerilen dogrulama esigi: **{default_thr:.3f}**\n\n"
            "Daha yuksek Recall (daha az hata kacirmak) icin esigi dusurebilirsiniz."
        )
        if code_model is not None:
            code_threshold = st.slider(
                "Python Kod Analizi Esigi",
                min_value=0.01,
                max_value=0.95,
                value=round(code_default_thr, 2),
                step=0.01,
                help="Python veri setinde dogrulama ile secilen esik. AST tahmini ve quality gate icin kullanilir.",
            )
            st.caption(
                f"Canli AST modeli: Python FLAML ({code_meta['best_estimator']}); "
                f"dogrulama esigi: {code_default_thr:.4f}."
            )
        else:
            code_threshold = code_default_thr

    tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🐍 Canli Kod Analizi (AST)",
        "🔍 Tekil Modul Analizi",
        "📂 Toplu CSV Tarama",
        "📊 AutoML Karsilastirmasi",
        "💰 Efor & Maliyet Simulatoru",
        "🧪 EDA & XAI (SHAP)",
    ])

    # ================= TAB 0: CANLI PYTHON KOD ANALIZI =================
    with tab0:
        if code_model is None or code_meta is None:
            st.error(
                "Python kod modeli bulunamadi (`models/python_flaml_model.joblib`). "
                "Canli AST analizi icin `python src/train_python_defects.py` komutunu calistirin."
            )
        st.subheader("Python Kaynak Kodundan Otomatik Metrik Cikarimi ve Hata Riski Tahmini")
        st.write(
            "Herhangi bir Python fonksiyonunu asagiya yapistirin; sistem AST ve tokenize analiziyle "
            "21 McCabe & Halstead metrigini otomatik cikarip AutoML modeli + SHAP ile risk analizi yapar."
        )

        simple_code = '''def ortalama_hesapla(sayilar):
    """Liste ortalamasini guvenli sekilde dondurur."""
    if not sayilar:
        return 0.0
    return sum(sayilar) / len(sayilar)
'''
        complex_code = '''def siparis_risk_hesapla(siparisler, musteri, kuponlar, stok_haritasi, kur_tablosu):
    toplam = 0.0
    hata_sayaci = 0
    for s in siparisler:
        if not s or "kalemler" not in s:
            hata_sayaci += 1
            continue
        for k in s["kalemler"]:
            kod = k.get("kod")
            adet = k.get("adet", 0)
            fiyat = k.get("fiyat", 0.0)
            para = k.get("para_birimi", "TRY")
            if kod not in stok_haritasi or stok_haritasi[kod] < adet:
                if musteri.get("vip") and adet < 10:
                    fiyat = fiyat * 1.15
                elif s.get("oncelik", 0) > 2:
                    hata_sayaci += 1
                    continue
                else:
                    return -1, hata_sayaci + 1
            kur = kur_tablosu.get(para, 1.0)
            ara = adet * fiyat * kur
            if s.get("kupon") in kuponlar:
                oran = kuponlar[s["kupon"]]
                if oran > 0.5 and not musteri.get("kurumsal"):
                    oran = 0.25
                ara = ara * (1.0 - oran)
            if ara > 10000 and musteri.get("risk_skoru", 0) > 70:
                if not s.get("onayli"):
                    hata_sayaci += 2
                    continue
            toplam += ara
    if hata_sayaci > 3 and toplam > 5000:
        return toplam * 1.2, hata_sayaci
    return toplam, hata_sayaci
'''

        if "code_input" not in st.session_state:
            st.session_state["code_input"] = complex_code

        b1, b2, b3 = st.columns([1, 1, 1.5])
        if b1.button("🟢 Basit Fonksiyon Yukle", width="stretch"):
            st.session_state["code_input"] = simple_code
            st.rerun()
        if b2.button("🔴 Karmasik Fonksiyon Yukle", width="stretch"):
            st.session_state["code_input"] = complex_code
            st.rerun()
        uploaded_py = b3.file_uploader("Veya .py dosyasi yukle", type=["py"], label_visibility="collapsed")
        if uploaded_py is not None:
            st.session_state["code_input"] = uploaded_py.read().decode("utf-8", errors="ignore")

        code_text = st.text_area(
            "Python Kodu",
            value=st.session_state["code_input"],
            height=240,
            key="code_area",
        )

        if code_text.strip() and code_model is not None:
            try:
                extracted = extract_kc1_metrics(code_text)
                code_row = pd.DataFrame(
                    [[extracted[c] for c in code_feature_cols]], columns=code_feature_cols
                )
                code_prob = float(code_model.predict_proba(code_row)[0, 1])

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("LOC (Satir)", int(extracted["loc"]))
                m2.metric("Cevrimsel Karmasiklik v(g)", int(extracted["v(g)"]))
                m3.metric("Dallanma (branchCount)", int(extracted["branchCount"]))
                m4.metric("Halstead Hata (b)", f"{extracted['b']:.3f}")

                c_left, c_right = st.columns([1, 1.5])
                with c_left:
                    grade, advice_list = generate_refactoring_advice(extracted, code_prob, code_threshold)
                    st.metric("Tahmini Hata Riski", f"%{code_prob * 100:.1f}", delta=f"Kalite Notu: {grade}", delta_color="off")
                    st.progress(min(max(code_prob, 0.0), 1.0))
                    if code_prob >= code_threshold:
                        st.error(f"⚠️ **RISKLI KOD YAPISI** (Esik: %{code_threshold * 100:.0f})")
                    else:
                        st.success(f"✅ **DUSUK RISKLI KOD YAPISI** (Esik: %{code_threshold * 100:.0f})")

                    st.markdown("**🛠️ Otomatik Refactoring Onerileri**")
                    for item in advice_list:
                        st.markdown(f"- {item}")

                with c_right:
                    explainer = load_explainer(code_model)
                    shap_vec = compute_single_shap(explainer, code_row)
                    fig = render_single_shap_bar(code_feature_cols, shap_vec)
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

                with st.expander("Cikarilan 21 Yazilim Metrigini Goruntule"):
                    st.dataframe(code_row.T.rename(columns={0: "Deger"}), width="stretch")
            except SyntaxError as syn_err:
                st.error(f"Python sozdizimi hatasi (satir {syn_err.lineno}): {syn_err.msg}")
            except Exception as exc:
                st.error(f"Kod analiz edilemedi: {exc}")

    # ================= TAB 1: TEKIL MODUL ANALIZI =================
    with tab1:
        st.subheader("Tekil Yazilim Modulu Hata Riski Tahmini")
        presets = meta.get("sample_presets", {})

        if "input_values" not in st.session_state:
            st.session_state["input_values"] = dict(presets.get("orta_risk", {c: 0.0 for c in feature_cols}))

        col_p1, col_p2, col_p3, _ = st.columns([1, 1, 1, 2])
        if col_p1.button("🟢 Dusuk Riskli Ornek Yukle", width="stretch"):
            st.session_state["input_values"] = dict(presets["dusuk_risk"])
            st.rerun()
        if col_p2.button("🟡 Orta Riskli Ornek Yukle", width="stretch"):
            st.session_state["input_values"] = dict(presets["orta_risk"])
            st.rerun()
        if col_p3.button("🔴 Yuksek Riskli Ornek Yukle", width="stretch"):
            st.session_state["input_values"] = dict(presets["yuksek_risk"])
            st.rerun()

        st.markdown("**Temel Yazilim Metrikleri**")
        user_inputs: dict[str, float] = {}
        cols_main = st.columns(5)
        for idx, col_name in enumerate(PRIMARY_METRICS):
            if col_name in feature_cols:
                val = float(st.session_state["input_values"].get(col_name, 0.0))
                user_inputs[col_name] = cols_main[idx % 5].number_input(
                    label=col_name,
                    value=val,
                    min_value=0.0,
                    step=1.0 if col_name not in ("b", "d", "i", "l") else 0.05,
                    help=METRIC_DESCRIPTIONS.get(col_name, col_name),
                    key=f"num_{col_name}",
                )

        other_metrics = [c for c in feature_cols if c not in PRIMARY_METRICS]
        with st.expander("Diger Halstead & McCabe Metrikleri (Gelismis)", expanded=False):
            cols_ext = st.columns(4)
            for idx, col_name in enumerate(other_metrics):
                val = float(st.session_state["input_values"].get(col_name, 0.0))
                user_inputs[col_name] = cols_ext[idx % 4].number_input(
                    label=col_name,
                    value=val,
                    min_value=0.0,
                    step=0.1,
                    help=METRIC_DESCRIPTIONS.get(col_name, col_name),
                    key=f"num_{col_name}",
                )

        row_df = pd.DataFrame([[user_inputs[c] for c in feature_cols]], columns=feature_cols)
        prob = float(model.predict_proba(row_df)[0, 1])
        is_defective = prob >= threshold

        st.divider()
        res_c1, res_c2 = st.columns([1, 1.5])
        with res_c1:
            st.metric("Tahmini Hata Olasiligi", f"%{prob * 100:.1f}")
            st.progress(min(max(prob, 0.0), 1.0))
            if is_defective:
                st.error(f"⚠️ **YUKSEK RISKLI MODUL (Hatali Tahmin)** — Esik: %{threshold * 100:.0f}")
                st.write("Oneri: Bu modul icin kod gozden gecirme (code review) ve birim test onceligi artirilmalidir.")
            else:
                st.success(f"✅ **DUSUK RISKLI MODUL (Hatasiz Tahmin)** — Esik: %{threshold * 100:.0f}")
                st.write("Oneri: Standart test sureci yeterlidir.")

        with res_c2:
            try:
                explainer = load_explainer(model)
                shap_vec = compute_single_shap(explainer, row_df)
                fig = render_single_shap_bar(feature_cols, shap_vec)
                st.pyplot(fig, width="stretch")
                plt.close(fig)
            except Exception as exc:
                st.warning(f"SHAP grafigi hesaplanamadi: {exc}")

    # ================= TAB 2: TOPLU CSV TARAMA =================
    with tab2:
        st.subheader("Toplu Yazilim Modulu Risk Taramasi (CSV)")
        st.write("NASA KC1 metrik sutunlarina sahip bir CSV yukleyerek tum modulleri risk sirasina gore tarayabilirsiniz.")

        sample_df = pd.DataFrame([
            presets["dusuk_risk"],
            presets["orta_risk"],
            presets["yuksek_risk"],
        ])
        st.download_button(
            label="📥 Ornek CSV Sablonu Indir (3 Modul)",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="kc1_ornek_moduller.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("CSV dosyasi yukleyin", type=["csv"])
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
                st.error(f"CSV dosyasi okunamadi: {exc}")
                batch_df = None

            if batch_df is not None and batch_df.empty:
                st.error("CSV dosyasinda tahmin edilecek satir bulunamadi.")
            elif batch_df is not None:
                missing_cols = [c for c in feature_cols if c not in batch_df.columns]
                if missing_cols:
                    st.error(f"Eksik sutunlar tespit edildi: {', '.join(missing_cols)}")
                else:
                    X_batch = batch_df[feature_cols].copy()
                    invalid_cols = []
                    for col_name in feature_cols:
                        original = X_batch[col_name]
                        numeric = pd.to_numeric(original, errors="coerce")
                        if (numeric.isna() & original.notna()).any():
                            invalid_cols.append(col_name)
                        X_batch[col_name] = numeric
                    if invalid_cols:
                        st.error(f"Sayisal olmayan deger iceren sutunlar: {', '.join(invalid_cols)}")
                    else:
                        X_batch = X_batch.replace([np.inf, -np.inf], np.nan).fillna(0)
                        probs = model.predict_proba(X_batch)[:, 1]
                        out_df = batch_df.copy()
                        out_df["Hata_Olasiligi"] = np.round(probs, 4)
                        out_df["Tahmin"] = np.where(probs >= threshold, "Hatali (Riskli)", "Hatasiz")
                        out_df = out_df.sort_values("Hata_Olasiligi", ascending=False)

                        k1, k2, k3 = st.columns(3)
                        k1.metric("Toplam Modul", len(out_df))
                        risky_n = int((probs >= threshold).sum())
                        k2.metric("Riskli Modul Sayisi", risky_n)
                        k3.metric("Risk Orani", f"%{(risky_n / len(out_df)) * 100:.1f}")

                        st.dataframe(out_df, width="stretch", height=360)
                        st.download_button(
                            label="Tahmin Sonuclarini Indir (CSV)",
                            data=out_df.to_csv(index=False).encode("utf-8"),
                            file_name="hata_tahmin_sonuclari.csv",
                            mime="text/csv",
                        )

    # ================= TAB 3: AUTOML KARSILASTIRMASI =================
    with tab3:
        st.subheader("AutoML (AutoGluon & FLAML) ve Klasik Modeller Karsilastirmasi")
        comp_path = RESULTS_DIR / "automl_comparison_kc1.csv"
        if comp_path.exists():
            comp_df = pd.read_csv(comp_path)
            st.dataframe(comp_df, width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        if (FIGURES_DIR / "04_model_comparison.png").exists():
            c1.image(str(FIGURES_DIR / "04_model_comparison.png"), caption="Model ROC-AUC ve F1-Score Karsilastirmasi")
        if (FIGURES_DIR / "05_roc_pr_curves.png").exists():
            c2.image(str(FIGURES_DIR / "05_roc_pr_curves.png"), caption="ROC ve Precision-Recall Egrileri")

        clean_path = RESULTS_DIR / "clean_dedup_comparison_kc1.csv"
        if clean_path.exists():
            st.markdown("#### Tekrarsiz (Deduplicated) & Sizintisiz Dogrulama Deneyi")
            st.caption(
                "NASA KC1 veri setindeki tekrarlanan (duplicate) satirlar temizlendiginde ve dogrulama yalnizca "
                "gercek veri (val_raw) uzerinde yapildiginda elde edilen gercekci genelleme skorlari:"
            )
            st.dataframe(pd.read_csv(clean_path), width="stretch", hide_index=True)

        if (FIGURES_DIR / "06_confusion_matrix_best.png").exists():
            st.image(str(FIGURES_DIR / "06_confusion_matrix_best.png"), width=420)

        cp_path = RESULTS_DIR / "cross_project_results.csv"
        if cp_path.exists():
            st.divider()
            st.markdown("#### Capraz Proje Genelleme Testi (Cross-Project Defect Prediction)")
            st.caption(
                "NASA KC1'de egitilen modelin hic yeniden egitilmeden (zero-shot) diger NASA yazilim "
                "projelerindeki (JM1, CM1, KC2) hata tahminleme performansi:"
            )
            st.dataframe(pd.read_csv(cp_path), width="stretch", hide_index=True)
            if (FIGURES_DIR / "08_cross_project_eval.png").exists():
                st.image(str(FIGURES_DIR / "08_cross_project_eval.png"), width=760)

    # ================= TAB 4: EFOR & MALIYET SIMULATORU =================
    with tab4:
        st.subheader("Effort-Aware (PofB@20) ve Maliyet Duyarli Karar Simulatoru")
        ec_path = RESULTS_DIR / "effort_cost_summary.json"
        if ec_path.exists():
            with open(ec_path, encoding="utf-8") as f:
                ec_summary = json.load(f)
            e1, e2, e3 = st.columns(3)
            e1.metric(
                "PofB@20 (Risk Yogunlugu)",
                f"%{ec_summary['pofb20_risk_density_ranking'] * 100:.1f}",
                delta="Rastgele (%20.0)'ye gore ~2x",
            )
            e2.metric("Popt Skoru (Risk Yogunlugu)", f"{ec_summary['popt_risk_density_ranking']:.3f}")
            e3.metric("PofB@20 (Olasilik Siralamasi)", f"%{ec_summary['pofb20_probability_ranking'] * 100:.1f}")

        if (FIGURES_DIR / "09_effort_aware_pofb20.png").exists():
            st.image(str(FIGURES_DIR / "09_effort_aware_pofb20.png"), width=780)

        st.divider()
        st.markdown("#### Canli Maliyet Duyarli Karar & Tasarruf Simulatoru")
        st.write(
            "Uretimde bir hatayi kacirma maliyeti (FN) ile bir modulu inceleme maliyetini (FP) ayarlayin; "
            "sistem NASA KC1 test kumesinde toplam maliyeti en aza indiren karar esigini ve tasarrufu anlik hesaplar."
        )
        pred_path = RESULTS_DIR / "test_predictions_kc1.csv"
        if pred_path.exists():
            pred_df = pd.read_csv(pred_path)
            s1, s2 = st.columns(2)
            cost_fn = s1.slider("Hata Kacirma Maliyeti (FN - Birim)", min_value=1.0, max_value=30.0, value=10.0, step=1.0)
            cost_fp = s2.slider("Kod Inceleme Maliyeti (FP - Birim)", min_value=1.0, max_value=10.0, value=1.0, step=0.5)

            sim = evaluate_cost_at_thresholds(
                pred_df["y_true"].values,
                pred_df["y_prob"].values,
                cost_fn=cost_fn,
                cost_fp=cost_fp,
            )

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Optimal Esik (t*)", f"{sim['optimal_threshold']:.2f}")
            k2.metric("Yakalanan Hata (Recall)", f"%{sim['recall_at_opt'] * 100:.1f}")
            k3.metric("Incelenen Modul Orani", f"%{sim['review_rate_at_opt'] * 100:.1f}")
            k4.metric("Maliyet Tasarrufu", f"%{sim['savings_vs_best_naive_pct']:.1f}", delta="En iyi naif stratejiye gore")

            fig_cost, ax_cost = plt.subplots(figsize=(8.5, 4.2))
            ax_cost.plot(sim["thresholds"], sim["costs"], color="#2b6cb0", lw=2.2, label="AutoML Toplam Maliyet")
            ax_cost.axhline(sim["cost_no_review"], color="#e53e3e", linestyle="--", lw=1.4, label=f"Hic Inceleme ({sim['cost_no_review']:.0f})")
            ax_cost.axhline(sim["cost_review_all"], color="#dd6b20", linestyle=":", lw=1.4, label=f"Tumunu Incele ({sim['cost_review_all']:.0f})")
            ax_cost.axvline(sim["optimal_threshold"], color="#2f855a", linestyle="--", lw=1.4, label=f"Optimal Esik ({sim['optimal_threshold']:.2f})")
            ax_cost.scatter([sim["optimal_threshold"]], [sim["optimal_cost"]], color="#2f855a", s=60, zorder=5)
            ax_cost.set_xlabel("Karar Esigi (Threshold)")
            ax_cost.set_ylabel("Toplam Maliyet (Birim)")
            ax_cost.set_title(f"Maliyet Egrisi (FN={cost_fn:.0f}, FP={cost_fp:.1f})")
            ax_cost.legend(fontsize=8.5)
            plt.tight_layout()
            st.pyplot(fig_cost, width="stretch")
            plt.close(fig_cost)

        cal_path = RESULTS_DIR / "calibration_comparison_kc1.csv"
        if cal_path.exists():
            st.divider()
            st.markdown("#### Model Olasilik Kalibrasyonu (Reliability Curve & Brier Score)")
            st.caption(
                "Tahmin edilen olasiliklarin gercek hata oranlariyla uyumunu olcer "
                "(Platt/Sigmoid ve Isotonic kalibrasyon yalnizca gercek dagilimli val_raw uzerinde egitilmistir)."
            )
            cal_sum_path = RESULTS_DIR / "calibration_summary.json"
            if cal_sum_path.exists():
                with open(cal_sum_path, encoding="utf-8") as f:
                    cal_sum = json.load(f)
                c1, c2, c3 = st.columns(3)
                c1.metric("En Iyi Yontem", cal_sum["best_method"])
                c2.metric("En Iyi Brier Score", f"{cal_sum['best_brier_score']:.4f}", delta=f"Ham: {cal_sum['raw_brier_score']:.4f}", delta_color="off")
                c3.metric("Brier Iyilesmesi", f"%{cal_sum['brier_improvement_pct']:.1f}")
            st.dataframe(pd.read_csv(cal_path), width="stretch", hide_index=True)
            if (FIGURES_DIR / "11_calibration_curve.png").exists():
                st.image(str(FIGURES_DIR / "11_calibration_curve.png"), width=820)

    # ================= TAB 5: EDA & XAI =================
    with tab5:
        st.subheader("Kesifsel Veri Analizi (EDA) ve Aciklanabilirlik (XAI)")
        eda_path = RESULTS_DIR / "eda_summary.json"
        if eda_path.exists():
            with open(eda_path, encoding="utf-8") as f:
                eda = json.load(f)
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Ham Modul Sayisi", eda["raw_rows"])
            e2.metric("Tekrarlanan Satir", eda["exact_duplicate_rows"])
            e3.metric("Hatali Orani (Ham)", f"%{eda['raw_defect_rate'] * 100:.1f}")
            e4.metric("Ozellik Sayisi", eda["num_features"])

        g1, g2 = st.columns(2)
        if (FIGURES_DIR / "01_class_distribution.png").exists():
            g1.image(str(FIGURES_DIR / "01_class_distribution.png"), caption="Sinif Dengesizligi ve SMOTE")
        if (FIGURES_DIR / "03_top_metrics_boxplot.png").exists():
            g2.image(str(FIGURES_DIR / "03_top_metrics_boxplot.png"), caption="Temel Metrik Dagilimlari")

        if (FIGURES_DIR / "02_correlation_heatmap.png").exists():
            st.image(str(FIGURES_DIR / "02_correlation_heatmap.png"), caption="Korelasyon Isi Haritasi", width=720)

        st.divider()
        st.markdown("#### Global SHAP & Ozellik Onemi Grafikleri")
        x1, x2 = st.columns(2)
        if (FIGURES_DIR / "07_shap_summary_flaml.png").exists():
            x1.image(str(FIGURES_DIR / "07_shap_summary_flaml.png"), caption="FLAML (TreeExplainer) SHAP Ozeti")
        if (ROOT_DIR / "Tablo2.png").exists():
            x2.image(str(ROOT_DIR / "Tablo2.png"), caption="AutoGluon (Colab - KernelExplainer) SHAP Ozeti")


if __name__ == "__main__":
    main()
