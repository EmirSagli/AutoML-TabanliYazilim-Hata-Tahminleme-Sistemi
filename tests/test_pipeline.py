"""
AutoML Yazilim Hata Tahminleme Sistemi - Otomatik Test Paketi.

Calistirmak icin:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import py_compile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.calibration_analysis import compute_ece
from src.code_metrics import extract_kc1_metrics, generate_refactoring_advice
from src.eda_and_preprocess import TARGET_COL, impute_with_train_median
from src.effort_and_cost_analysis import compute_popt, evaluate_cost_at_thresholds
from src.mine_python_dataset import collect_functions, innermost_function, is_bug_fix, is_source_file
from src.quality_gate import extract_functions_from_file, scan_target


ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"


class TestCodeMetricsExtractor(unittest.TestCase):
    def test_basit_ve_karmasik_kod_ayrimi(self):
        basit = "def topla(a, b):\n    return a + b\n"
        karmasik = (
            "def kontrol(liste, sinir):\n"
            "    toplam = 0\n"
            "    for x in liste:\n"
            "        if x > sinir and x % 2 == 0:\n"
            "            toplam += x\n"
            "        elif x < 0:\n"
            "            continue\n"
            "        else:\n"
            "            toplam -= 1\n"
            "    return toplam\n"
        )
        m_basit = extract_kc1_metrics(basit)
        m_karmasik = extract_kc1_metrics(karmasik)

        self.assertEqual(len(m_basit), 21)
        self.assertEqual(len(m_karmasik), 21)
        self.assertGreater(m_karmasik["v(g)"], m_basit["v(g)"])
        self.assertGreater(m_karmasik["loc"], m_basit["loc"])
        self.assertGreater(m_karmasik["branchCount"], m_basit["branchCount"])
        self.assertGreater(m_karmasik["v"], m_basit["v"])

    def test_bos_kod_hata_verir(self):
        with self.assertRaises(ValueError):
            extract_kc1_metrics("   \n  ")

    def test_sozdizimi_hatali_kod_hata_verir(self):
        with self.assertRaises(SyntaxError):
            extract_kc1_metrics("def bozuk(:\n    pass")

    def test_refactoring_onerisi_uretir(self):
        m = {
            "loc": 55.0,
            "v(g)": 14.0,
            "branchCount": 20.0,
            "b": 0.45,
            "lOCode": 45.0,
            "lOComment": 0.0,
        }
        grade, advice = generate_refactoring_advice(m, defect_prob=0.82, threshold=0.25)
        self.assertTrue(grade.startswith("D"))
        self.assertGreaterEqual(len(advice), 4)


class TestPreprocessingAndModel(unittest.TestCase):
    def test_sizintisiz_medyan_doldurma(self):
        train_df = pd.DataFrame({"a": [1.0, 3.0, np.nan], TARGET_COL: [0, 1, 0]})
        test_df = pd.DataFrame({"a": [np.nan, 100.0], TARGET_COL: [1, 0]})
        tr_clean, te_clean = impute_with_train_median(train_df, test_df)

        # Train medyani 2.0 oldugu icin testteki NaN de 2.0 ile dolmali (100.0 sizmamali)
        self.assertEqual(tr_clean["a"].iloc[2], 2.0)
        self.assertEqual(te_clean["a"].iloc[0], 2.0)

    def test_kayitli_model_ve_shap_calisir(self):
        model = joblib.load(MODELS_DIR / "best_flaml_model.joblib")
        with open(MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
            meta = json.load(f)

        feature_cols = meta["feature_cols"]
        self.assertEqual(len(feature_cols), 21)

        low_row = pd.DataFrame([[meta["sample_presets"]["dusuk_risk"][c] for c in feature_cols]], columns=feature_cols)
        high_row = pd.DataFrame([[meta["sample_presets"]["yuksek_risk"][c] for c in feature_cols]], columns=feature_cols)

        p_low = float(model.predict_proba(low_row)[0, 1])
        p_high = float(model.predict_proba(high_row)[0, 1])

        self.assertGreaterEqual(p_low, 0.0)
        self.assertLessEqual(p_high, 1.0)
        self.assertGreater(p_high, p_low)

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(high_row)
        arr = np.asarray(sv[1] if isinstance(sv, list) else sv)
        self.assertEqual(arr.shape[1], 21)

    def test_sonuc_dosyalari_ve_uygulama_derlenir(self):
        self.assertTrue((RESULTS_DIR / "automl_comparison_kc1.csv").exists())
        self.assertTrue((RESULTS_DIR / "clean_dedup_comparison_kc1.csv").exists())
        self.assertTrue((RESULTS_DIR / "cross_project_results.csv").exists())
        self.assertTrue((RESULTS_DIR / "effort_cost_summary.json").exists())
        self.assertTrue((RESULTS_DIR / "calibration_comparison_kc1.csv").exists())
        self.assertTrue((RESULTS_DIR / "calibration_summary.json").exists())
        self.assertTrue((RESULTS_DIR / "test_predictions_kc1.csv").exists())
        self.assertTrue((RESULTS_DIR / "eda_summary.json").exists())
        py_compile.compile(str(ROOT_DIR / "app.py"), doraise=True)

    def test_effort_aware_ve_maliyet_hesabi(self):
        pred_df = pd.read_csv(RESULTS_DIR / "test_predictions_kc1.csv")
        pofb20, popt = compute_popt(
            pred_df["loc"].values,
            pred_df["y_true"].values,
            pred_df["y_prob"].values / np.clip(pred_df["loc"].values, 1.0, None),
        )
        self.assertGreater(pofb20, 0.25)
        self.assertGreater(popt, 0.55)

        sim = evaluate_cost_at_thresholds(pred_df["y_true"].values, pred_df["y_prob"].values, cost_fn=10.0, cost_fp=1.0)
        self.assertGreater(sim["savings_vs_best_naive_pct"], 10.0)

    def test_quality_gate_cli_taramasi(self):
        report_df = scan_target(ROOT_DIR / "src" / "code_metrics.py", max_risk=0.70)
        self.assertGreaterEqual(len(report_df), 4)
        self.assertIn("Hata_Riski", report_df.columns)

    def test_olasilik_kalibrasyonu_sonuclari(self):
        ece_perfect = compute_ece(np.array([0, 0, 1, 1]), np.array([0.0, 0.0, 1.0, 1.0]))
        self.assertAlmostEqual(ece_perfect, 0.0, places=6)

        cal_df = pd.read_csv(RESULTS_DIR / "calibration_comparison_kc1.csv")
        self.assertEqual(len(cal_df), 3)
        self.assertIn("Brier Score", cal_df.columns)
        self.assertIn("ECE (8-bin)", cal_df.columns)
        self.assertTrue((cal_df["Brier Score"] < 0.30).all())


class TestPythonDefectMining(unittest.TestCase):
    def test_bug_fix_commit_siniflandirma(self):
        self.assertTrue(is_bug_fix("Fix crash when header is None"))
        self.assertTrue(is_bug_fix("Handle empty body\n\nFixes #1234"))
        self.assertFalse(is_bug_fix("Fix typo in docs"))
        self.assertFalse(is_bug_fix("fix type hints for Response"))
        self.assertFalse(is_bug_fix("Add new streaming API"))

    def test_kaynak_dosya_filtresi(self):
        self.assertTrue(is_source_file("src/httpx/_client.py"))
        self.assertFalse(is_source_file("tests/test_client.py"))
        self.assertFalse(is_source_file("src/pip/_vendor/rich/text.py"))
        self.assertFalse(is_source_file("docs/conf.py"))

    def test_fonksiyon_eslestirme_nitelikli_ad(self):
        src = (
            "class A:\n"
            "    def f(self):\n"
            "        def inner():\n"
            "            return 1\n"
            "        return inner()\n"
            "\n"
            "def g():\n"
            "    return 2\n"
        )
        funcs = collect_functions(src)
        names = {f["qualname"] for f in funcs}
        self.assertEqual(names, {"A.f", "A.f.inner", "g"})
        self.assertEqual(innermost_function(funcs, 4), "A.f.inner")
        self.assertEqual(innermost_function(funcs, 5), "A.f")
        self.assertEqual(innermost_function(funcs, 8), "g")
        self.assertIsNone(innermost_function(funcs, 6))

    def test_python_veri_seti_ve_modeli(self):
        df = pd.read_csv(ROOT_DIR / "datasets" / "python_defects.csv")
        self.assertGreater(len(df), 10000)
        self.assertGreaterEqual(df["project"].nunique(), 10)
        self.assertTrue(set(df["defects"].unique()) <= {0, 1})
        for col in ["prior_changes", "prior_fixes", "prior_authors", "file_prior_changes"]:
            self.assertIn(col, df.columns)

        with open(MODELS_DIR / "python_model_metadata.json", encoding="utf-8") as f:
            meta = json.load(f)
        model = joblib.load(MODELS_DIR / "python_flaml_model.joblib")
        prob = model.predict_proba(df[meta["feature_cols"]].head(50))[:, 1]
        self.assertTrue(((prob >= 0) & (prob <= 1)).all())

    def test_quality_gate_sinif_metotlarini_atlamaz(self):
        # Girintili sinif metotlari dedent edilmeden ast.parse'a verildiginde atlaniyordu
        import tempfile

        code = "class Sepet:\n    def toplam(self, x):\n        if x:\n            return x * 2\n        return 0\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ornek.py"
            path.write_text(code, encoding="utf-8")
            funcs = extract_functions_from_file(path)
        self.assertEqual(len(funcs), 1)
        metrics = extract_kc1_metrics(funcs[0]["source"])
        self.assertGreaterEqual(metrics["v(g)"], 2)


class TestLLMComparison(unittest.TestCase):
    def test_llm_cevap_ayristirma(self):
        from src.llm_defect_eval import parse_risk

        self.assertEqual(parse_risk('{"risk": 35, "reason": "kenar durum yok"}'), (35.0, "kenar durum yok"))
        self.assertEqual(parse_risk('Sonuc: "risk": 80')[0], 80.0)
        self.assertIsNone(parse_risk("anlamsiz cevap")[0])

    def test_llm_ornek_dosyasi(self):
        rows = [json.loads(l) for l in (ROOT_DIR / "datasets" / "llm_sample.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 400)
        self.assertEqual(sum(r["label"] for r in rows), 100)
        self.assertEqual(len({r["id"] for r in rows}), 400)
        for r in rows[:20]:
            self.assertTrue(r["code"].lstrip().startswith(("def ", "async def ")))

    def test_llm_deney_sonuclari(self):
        import py_compile

        py_compile.compile(str(ROOT_DIR / "src" / "llm_local_eval.py"), doraise=True)
        pred = ROOT_DIR / "results" / "llm" / "predictions_local_qwen2.5-coder-7b-instruct.jsonl"
        preds = [json.loads(l) for l in pred.read_text(encoding="utf-8").splitlines() if l.strip()]
        sample_ids = {json.loads(l)["id"] for l in (ROOT_DIR / "datasets" / "llm_sample.jsonl").read_text(encoding="utf-8").splitlines()}
        self.assertEqual({p["id"] for p in preds}, sample_ids)
        self.assertTrue(all(0 <= p["risk"] <= 100 for p in preds))


class TestProcessNormalization(unittest.TestCase):
    def test_proje_ici_siralar_etiketlerden_bagimsiz(self):
        from src.process_normalization_eval import project_percentiles
        from src.train_python_defects import PROCESS_COLS

        frame = pd.DataFrame({
            "project": ["a", "a", "a", "b", "b"],
            "defects": [0, 1, 0, 1, 0],
            **{col: [1, 3, 3, 20, 10] for col in PROCESS_COLS},
        })
        ranks = project_percentiles(frame)
        np.testing.assert_allclose(ranks[PROCESS_COLS[0]], [1 / 3, 5 / 6, 5 / 6, 1, 0.5])
        frame["defects"] = 1 - frame["defects"]
        pd.testing.assert_frame_equal(ranks, project_percentiles(frame))


if __name__ == "__main__":
    unittest.main()
