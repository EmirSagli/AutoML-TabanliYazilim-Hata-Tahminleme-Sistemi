# AutoML Tabanlı Yazılım Hata Tahminleme Sistemi

Bu proje, yazılım mühendisliği kod metriklerinden (McCabe ve Halstead metrikleri) yararlanarak hatalı (defective) yazılım modüllerini önceden tahmin eden, **AutoML** (AutoGluon & FLAML), **sınıf dengesizliği yönetimi** (SMOTE + doğrulama kümesinde eşik optimizasyonu) ve **açıklanabilir yapay zeka** (SHAP) tabanlı bir uçtan uca sistemdir.

## Proje Yapısı

```text
├── .github/workflows/ci.yml            # GitHub Actions otomatik test + AutoML Quality Gate CI hattı
├── app.py                              # Canlı Streamlit web uygulaması (6 sekme: AST Kod Analizi, Tekil, CSV, AutoML, Efor/Maliyet, EDA/XAI)
├── src/
│   ├── code_metrics.py                 # Python kaynak kodundan AST ile 21 McCabe/Halstead metriği çıkarıcı + Refactoring önerileri
│   ├── eda_and_preprocess.py           # NASA KC1 indirme, EDA grafikleri ve sızıntısız veri bölme
│   ├── train_and_compare.py            # FLAML AutoML, Baseline modeller, eşik optimizasyonu ve SHAP
│   ├── cross_project_eval.py           # Çapraz proje (KC1 → KC2 & JM1) sıfır-atış genelleme testi
│   ├── effort_and_cost_analysis.py     # Effort-Aware (PofB@20, Popt) ve Maliyet Duyarlı karar analizi
│   ├── calibration_analysis.py         # Olasılık kalibrasyonu (Reliability Curve, Brier Score, ECE)
│   └── quality_gate.py                 # CLI AutoML Kalite Kapısı (`python src/quality_gate.py src/`)
├── tests/
│   └── test_pipeline.py                # Otomatik birim ve entegrasyon testleri (6 test)
├── docs/
│   ├── PROJE_OZETI.md                  # Teslime hazır akademik proje özeti
│   └── SUNUM_PLANI.md                  # 11 slaytlık PPTX sunum planı
├── models/
│   ├── best_flaml_model.joblib         # Streamlit için kaydedilmiş en iyi FLAML modeli
│   └── model_metadata.json             # Optimal eşik, metrikler ve örnek modül ön ayarları
├── results/
│   ├── automl_comparison_kc1.csv       # AutoGluon + FLAML + Klasik modeller karşılaştırma tablosu
│   ├── clean_dedup_comparison_kc1.csv  # Tekrarsız (deduplicated) sızıntısız deney sonuçları
│   ├── eda_summary.json                # Veri seti özet istatistikleri
│   └── figures/                        # EDA, ROC/PR, Confusion Matrix ve SHAP grafikleri
├── notebooks/
│   └── 01_eda_preprocessing.ipynb      # İlk Colab ön işleme notebook'u
├── 02_eda_preprocessing.ipynb          # Colab AutoGluon & SHAP notebook'u
├── Tablo1.png / Tablo2.png             # AutoGluon (Colab) özellik önemi ve SHAP grafikleri
├── AI_TARTISMA                         # Ekip içi AI koordinasyon ve ilerleme kaydı
└── requirements.txt                    # Python bağımlılıkları
```

## Veri Seti ve Temel EDA Bulguları (NASA KC1)

- **Kaynak:** OpenML `kc1` (`data_id=1067`) — `2109` modül, `21` sayısal kod metriği, `0` eksik değer.
- **Sınıf Dengesizliği:** `1783` hatasız (`0`), `326` hatalı (`1`) — hatalı modül oranı `%15.5`.
- **Tekrarlanan Satır (Duplicate) Analizi:** Ham KC1 veri setinde **897 birebir tekrarlanan satır** (%42.5) tespit edilmiştir. Tekrarlar temizlendiğinde (`1212` benzersiz modül) hatalı modül oranı `%26.0`'a yükselmektedir.

## Model Karşılaştırma Özeti (Standart %80/%20 Test Kümesi)

| Model | Eğitim Verisi | Eşik | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FLAML AutoML** | SMOTE | 0.500 | 0.8555 | 0.5286 | 0.5692 | **0.5481** | 0.8245 | 0.5434 |
| **FLAML AutoML (Eşik Opt.)** | Raw | 0.216 | 0.8081 | 0.4286 | **0.7385** | 0.5424 | 0.8255 | **0.5742** |
| **XGBoost** | SMOTE | 0.500 | 0.8626 | 0.5614 | 0.4923 | 0.5246 | 0.8041 | 0.5055 |
| **RandomForest** | SMOTE | 0.500 | 0.8436 | 0.4930 | 0.5385 | 0.5147 | 0.8254 | 0.5248 |
| **FLAML AutoML** | Raw | 0.500 | **0.8815** | 0.7027 | 0.4000 | 0.5098 | 0.8255 | **0.5742** |
| **AutoGluon (Colab)** | SMOTE | 0.500 | 0.8365 | 0.4730 | 0.5385 | 0.5036 | **0.8321** | — |
| **LightGBM** | Raw | 0.500 | 0.8791 | 0.6944 | 0.3846 | 0.4950 | 0.8085 | 0.5638 |
| **AutoGluon (Colab)** | Raw | 0.500 | 0.8720 | **0.7037** | 0.2923 | 0.4130 | 0.8263 | — |
| **LogisticRegression** | Raw | 0.500 | 0.8578 | 0.6087 | 0.2154 | 0.3182 | 0.7883 | 0.4941 |

> **Metodoloji Notu:** H2O AutoML yeni sürümlerinde lisans hatası (`H2O LICENSE ERROR`) verdiği için açık kaynaklı **Microsoft FLAML** kullanılmıştır. FLAML eğitiminde veri sızıntısını önlemek için SMOTE yalnızca eğitim alt kümesine uygulanmış, doğrulama ve eşik seçimi gerçek dağılımlı `val_raw` kümesi üzerinde yapılmıştır (`val_auc=0.8557` vs `test_auc=0.8245`).

## Kurulum ve Çalıştırma

```bash
# 1. Sanal ortam oluşturun ve bağımlılıkları kurun
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt

# 2. (İsteğe bağlı) EDA ve model eğitimini yeniden çalıştırın
python src/eda_and_preprocess.py
python src/train_and_compare.py

# 3. Streamlit web uygulamasını başlatın
streamlit run app.py
```
