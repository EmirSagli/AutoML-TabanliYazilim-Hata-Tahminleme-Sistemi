# Sunum (PPTX) Slayt Planı (10-12 Slayt)

Bu plan, ekip arkadaşlarının `results/figures/` ve `Tablo1.png`/`Tablo2.png` görsellerini kullanarak hızlıca PPTX hazırlaması için oluşturulmuştur.

1. **Kapak Slaydı:** Proje adı, ekip üyeleri, ders bilgisi (Konu 3: AutoML + Konu 4: Yazılım Kalite ve Hata Tahminleme).
2. **Problem Tanımı & Motivasyon:** Yazılım hatalarının maliyeti, statik kod metrikleri (McCabe & Halstead), sınıf dengesizliği ve neden AutoML?
3. **Veri Seti & EDA (NASA KC1):** 2109 modül, 21 özellik, %15.5 hatalı oranı.
   - *Görsel:* `results/figures/01_class_distribution.png`
4. **Kod Metrikleri İlişkisi & Veri Kalitesi Bulgusu:** Korelasyonlar, kutu grafikleri ve **897 tekrarlanan satır (%42.5)** tespiti.
   - *Görseller:* `results/figures/02_correlation_heatmap.png`, `results/figures/03_top_metrics_boxplot.png`
5. **Sistem Mimarisi & Sızıntısız Metodoloji:** Train/Val/Test ayrımı, SMOTE'un yalnızca eğitime uygulanması, H2O lisans sorunu yerine FLAML seçimi ve `val_raw` üzerinde eşik optimizasyonu.
6. **AutoML & Baseline Karşılaştırma Sonuçları:** AutoGluon vs FLAML vs XGBoost/LightGBM/RF/LR tablosu.
   - *Veri:* `results/automl_comparison_kc1.csv`
   - *Görsel:* `results/figures/04_model_comparison.png`
7. **Eşik Optimizasyonu, ROC & Precision-Recall Analizi:** Dengesiz veride PR-AUC ve Recall (%29 → %74) kazanımı.
   - *Görseller:* `results/figures/05_roc_pr_curves.png`, `results/figures/06_confusion_matrix_best.png`
8. **Akademik Tartışma (Tekrarsız / Deduplicated Deney):** 897 tekrar temizlendiğinde skor değişimi (`0.83 → 0.62`) ve literatür paralelliği.
   - *Veri:* `results/clean_dedup_comparison_kc1.csv`
9. **Açıklanabilir Yapay Zeka (XAI — SHAP & Özellik Önemi):** Hangi kod metrikleri hatayı tetikliyor (`b`, `loc`, `lOCode`, `v(g)`, `uniq_Opnd`)?
   - *Görseller:* `Tablo1.png`, `Tablo2.png`, `results/figures/07_shap_summary_flaml.png`
10. **Canlı Demo — Streamlit Uygulaması (`app.py`):** Python kodu yapıştırıp AST ile anlık 21 metrik çıkarımı + hata riski + SHAP grafiği gösterimi!
11. **Sonuç, Kısıtlar ve Gelecek Çalışmalar:** Çapraz proje hata tahminleme (JM1, CM1, PC1), CI/CD (GitHub Actions) entegrasyonu.
