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
│   ├── quality_gate.py                 # CLI AutoML Kalite Kapısı (`python src/quality_gate.py src/`)
│   ├── mine_python_dataset.py          # 16 gerçek Python projesinin commit geçmişinden kendi hata veri setimizi üretir
│   ├── train_python_defects.py         # Python veri setinde AutoML: Kod vs Süreç metrikleri, LOPO, KC1→Python
│   ├── temporal_eval.py                # Zaman tabanlı test: 2019 verisiyle eğit → 2021 hatalarını tahmin et
│   ├── export_llm_sample.py            # LLM deneyi için 400 fonksiyonun kaynak kodunu dışa aktarır
│   ├── llm_defect_eval.py              # LLM (Gemini/Claude/GPT, API) vs AutoML karşılaştırması
│   └── llm_local_eval.py               # Açık kaynak LLM (Qwen2.5-Coder-7B) ile GPU üzerinde aynı deney (Kaggle)
├── tests/
│   └── test_pipeline.py                # Otomatik birim ve entegrasyon testleri
├── docs/
│   ├── PROJE_OZETI.md                  # Teslime hazır akademik proje özeti
│   └── SUNUM_PLANI.md                  # 11 slaytlık PPTX sunum planı
├── datasets/
│   ├── python_defects.csv              # Kendi ürettiğimiz Python hata veri seti (18.655 fonksiyon, 16 proje)
│   ├── python_defects_summary.json     # Proje bazlı özet + snapshot commit'leri (tekrar üretilebilirlik)
│   ├── python_defects_2019.csv / _2021.csv  # Zaman tabanlı deney için 2 yıllık pencereli snapshot'lar
│   └── llm_sample.jsonl                # LLM karşılaştırması için 400 fonksiyon (kaynak kod + etiket + AutoML skoru)
├── models/
│   ├── best_flaml_model.joblib         # Streamlit için kaydedilmiş en iyi FLAML modeli (NASA KC1)
│   ├── python_flaml_model.joblib       # Python veri setiyle eğitilmiş FLAML modeli (21 kod metriği)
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

> **Canli Python kod analizi ve esiklerin anlami:** AST sekmesi ile CLI quality gate, Python projelerinden uretilen veriyle egitilmis `python_flaml_model.joblib` modelini kullanir. Notlarda raporlanan KC1 modelinin Python fonksiyonlarinin `%67.5`'ini hatali isaretlemesi (gercek oran `%6.7`) nedeniyle bu iki Python odakli ozellik Python modeline gecirilmistir. Tekil modul/CSV ve NASA deneyleri KC1 modelini kullanmaya devam eder. Tablodaki `0.216` degeri Raw modelin F1-optimal esigidir; Streamlit'te kullanilan SMOTE modelinin esigi `model_metadata.json` icindeki `0.2615` degeridir. Iki esik farkli egitim setleri ve modeller icin hesaplanmistir.
## Kendi Python Hata Veri Setimiz (Özgün Katkı)

NASA KC1 C/C++ projelerinden üretilmiş, eski ve %42.5'i tekrarlı bir veri setidir. Uygulamadaki canlı AST sekmesi ise **Python** kodunu analiz eder. Bu yüzden GitHub'daki **16 gerçek açık kaynak Python projesinin** (requests, flask, click, jinja, werkzeug, httpx, black, rich, pytest, pip, scrapy, aiohttp, tornado, marshmallow, attrs, sqlalchemy) commit geçmişinden kendi veri setimizi ürettik (`src/mine_python_dataset.py`):

- **Snapshot:** 2021-01-01 itibarıyla tüm kaynak fonksiyonlar (test, doküman, vendored kod hariç) → KC1 ile aynı 21 metrik.
- **Etiket:** Sonraki 4 yıl içinde bir *bug-fix* commit'i tarafından değiştirilen fonksiyon `defects=1` (SZZ benzeri; doküman/typo/typing commit'leri ve 10'dan fazla fonksiyona dokunan toplu commit'ler elenir).
- **Süreç metrikleri:** Snapshot öncesi 2 yılda fonksiyonun aldığı commit sayısı, bug-fix sayısı, geliştirici sayısı ve dosyanın değişiklik sayısı (yalnızca geçmişe bakar → etikete sızıntı yok).
- **Sonuç:** `18.655` fonksiyon, `1.244` hatalı (`%6.7`), `%22.3` birebir tekrarlı metrik satırı (çoğu tek satırlık getter/property).

| Deney | Bulgu |
| :--- | :--- |
| **KC1 modeli → Python (sıfır atış)** | ROC-AUC `0.673`, fonksiyonların `%67.5`'ini hatalı işaretliyor (gerçek oran `%6.7`) → C/C++ ile eğitilmiş model Python'da kullanılamaz |
| **Python, karma bölme (FLAML, Kod)** | ROC-AUC `0.744`, PR-AUC `0.202` (sadece LOC: `0.728` / `0.173`) |
| **Python, karma bölme (FLAML, Kod + Süreç)** | ROC-AUC `0.761`, PR-AUC `0.263` (PR-AUC'de `%30` artış) |
| **Projeler arası LOPO (16 proje, FLAML)** | Kod `0.739`, Süreç `0.643`, Kod+Süreç `0.730`, Sadece LOC `0.746` ROC-AUC; Kod vs LOC farkı anlamsız (Wilcoxon `p=0.63`) |

| **Zaman tabanlı, havuz (2019 → 2021)** | Sadece LOC `0.718` / `0.086`; LR Kod `0.737` / `0.091`; LR Kod+Süreç `0.744` / `0.110` (ROC / PR-AUC) |
| **Zaman tabanlı, proje içi (10 proje)** | Sadece LOC `0.740`, FLAML Kod `0.724`, FLAML Kod+Süreç `0.663` ROC-AUC |
| **LLM vs AutoML (400 fonksiyon, Qwen2.5-Coder-7B)** | LLM `0.519` ROC / `0.258` PR-AUC (rastgeleye yakın); AutoML `0.727` / `0.458`; Sadece LOC `0.730` / `0.479`; AutoML − LLM farkı anlamlı (bootstrap %95 GA: LLM−AutoML `[-0.279, -0.133]`) |

**Yorum:** Python fonksiyonlarında 21 statik metrik, büyük ölçüde *boyut* (LOC) bilgisini taşımaktadır. Süreç metrikleri aynı projeler içinde katkı sağlarken, mutlak değerleri projenin aktivite düzeyine bağlı olduğu için projeler arasında genellenmemektedir.

```bash
python src/mine_python_dataset.py      # veri setini yeniden üretir (~30 dk, repolar data/repos altına klonlanır)
python src/train_python_defects.py     # deneyler (~20 dk) -> results/python/, results/figures/12-14
python src/temporal_eval.py            # zaman tabanlı test (~5 dk) -> results/figures/16_temporal_eval.png

# LLM karşılaştırması - açık kaynak model, GPU'da (Kaggle T4 x2, ~7 dk):
python src/llm_local_eval.py
# veya API ile (Google AI Studio'dan ücretsiz Gemini API anahtarı)
$env:GEMINI_API_KEY = "..."            # Windows PowerShell
python src/llm_defect_eval.py --limit 20   # önce 20 fonksiyonla dene
python src/llm_defect_eval.py              # 400 fonksiyon (~30-40 dk, kaldığı yerden devam eder)
```

## Ek deneyler ve teslim dosyaları

- [Proje özeti](docs/PROJE_OZETI.md), [makale](docs/MAKALE.md) ve [PowerPoint sunumu](docs/AutoML_Hata_Tahminleme_Sunumu.pptx)
- [Sunum akışı](docs/SUNUM_PLANI.md)
- Proje içi süreç sıralaması deneyini çalıştırmak için `python -m src.process_normalization_eval` komutunu kullanın. Sonuçlar `results/python/process_normalization_*` dosyalarına yazılır. Hedef projenin etiketsiz özellik dağılımı sıralamada kullanılır.

### Yerel Qwen deneyi

Qwen deneyi API anahtarı gerektirmez. GPU ve uygun PyTorch kurulumu gerekir. Donanıma uygun PyTorch kurulumunu [resmî yönergeden](https://pytorch.org/get-started/locally/) seçin. Ardından isteğe bağlı bağımlılıkları kurup deneyi başlatın.

```bash
pip install -r requirements-llm-local.txt
python src/llm_local_eval.py
```

Varsayılan model 7B parametrelidir ve model ağırlıklarını indirir. Bellek yetersizse `--batch-size` değerini düşürün. Tahminler dosyaya eklenerek devam ettirilir. GPU kurulumu ve model indirme için gerekli kaynaklar donanıma göre değişir.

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
