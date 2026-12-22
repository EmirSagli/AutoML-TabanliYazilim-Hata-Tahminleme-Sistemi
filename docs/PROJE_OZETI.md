# Proje Özeti: AutoML Tabanlı Yazılım Hata Tahminleme Sistemi

## Güncel özet

Sistem, inceleme için riskli fonksiyonları sıralamayı amaçlar. NASA KC1 temel karşılaştırması yanında 16 Python projesinden üretilen 18.655 fonksiyonla karma, proje dışı ve zaman tabanlı değerlendirme yapıldı. Python etiketleri sonraki dört yılda düzeltme commit’lerinde değişen fonksiyonlara dayanır. Etiketler doğrulanmış hata kayıtlarının yerine kullanılan yaklaşık bir ölçüdür.

| Deney | Sonuç |
| --- | --- |
| Karma bölme, FLAML kod | ROC-AUC 0,7443, PR-AUC 0,2022 |
| Karma bölme, FLAML kod ve süreç | ROC-AUC 0,7614, PR-AUC 0,2632 |
| Proje dışı, LOC ve FLAML kod | Ortalama ROC-AUC sırasıyla 0,7459 ve 0,739 |
| Zaman, 2019 ile eğitim ve 2021 ile havuz testi | LR kod ve süreç ROC-AUC 0,7438, PR-AUC 0,1097 |
| Qwen, seçilmiş 400 fonksiyon | ROC-AUC 0,5187, PR-AUC 0,2582 |

Süreç metriklerini proje içinde yüzdelik sıraya dönüştüren ek deneyde, ham süreç özelliklerine göre ortalama ROC-AUC farkı 0,0023 oldu. Eşleştirilmiş Wilcoxon p değeri 0,910 idi. Dönüşüm hedef projenin etiketsiz özellik dağılımını kullanır. Bu nedenle hedef projenin toplu verisine erişim gerektirir. Ayrıntılar [deney özetinde](../results/python/process_normalization_summary.json) bulunur.

Qwen örneği 100 pozitif ve 300 negatif fonksiyon içerir. PR-AUC, bu seçilmiş sınıf oranından etkilenir. Sonuç tek model ve istem için geçerlidir. Karma bölmede benzer fonksiyonlar farklı kümelere düşebilir.

Akademik metin [makalede](MAKALE.md), sunum [PowerPoint dosyasında](AutoML_Hata_Tahminleme_Sunumu.pptx) ve demo akışı [sunum planında](SUNUM_PLANI.md) yer alır.

## 1. Amaç ve Problem Tanımı
Yazılım geliştirme yaşam döngüsünde hataların (defects) üretim ortamına geçmeden önce tespit edilmesi, test maliyetlerini ciddi ölçüde azaltır. Ancak yazılım hata veri setleri iki temel zorluk barındırır: (1) **sınıf dengesizliği** (hatalı modüllerin azınlıkta olması) ve (2) **doğru model/hiperparametre seçiminin** manuel olarak zaman alıcı olması. Bu projede, **Konu 3 (AutoML)** ve **Konu 4 (Yazılım Kalite ve Hata Tahminleme)** birleştirilerek, statik kod metriklerinden hatalı yazılım modüllerini otomatik ve açıklanabilir biçimde tahmin eden uçtan uca bir sistem geliştirilmiştir.

## 2. Veri Seti ve Keşifsel Veri Analizi (NASA KC1)
- **Veri Seti:** OpenML üzerinden alınan **NASA KC1** veri seti (`2109` modül, `21` McCabe & Halstead yazılım metriği, `0` eksik değer).
- **Sınıf Dağılımı:** `1783` hatasız (`%84.5`), `326` hatalı (`%15.5`).
- **Veri Kalitesi Bulgusu (Tekrarlanan Satırlar):** Yapılan EDA sonucunda ham veri setinde **897 birebir tekrarlanan satır** (`%42.5`) tespit edilmiştir. Tekrarlar temizlendiğinde (`1212` benzersiz modül) hatalı modül oranı `%26.0`'a çıkmaktadır. Bu bulgu, literatürdeki NASA MDP veri seti eleştirileriyle (Shepperd vd., 2013) örtüşmektedir.

## 3. Yöntem
1. **Veri Sızıntısız Ön İşleme:** Eğitim (%80) ve test (%20) kümeleri stratified olarak ayrılmıştır. Eksik değer doldurma ve **SMOTE** yalnızca eğitim kümesine uygulanmıştır.
2. **İki Farklı AutoML Çerçevesi + Klasik Baselinelar:**
   - **AutoGluon Tabular** (Colab ortamında `Raw` ve `SMOTE` verisiyle).
   - **Microsoft FLAML AutoML** (H2O AutoML yeni sürümlerde lisans hatası verdiği için açık kaynaklı alternatif olarak seçilmiştir; model ve hiperparametre seçimi gerçek dağılımlı `val_raw` doğrulama kümesi üzerinde yapılarak SMOTE kaynaklı validation sızıntısı önlenmiştir).
   - **Klasik Baselinelar:** `LogisticRegression`, `RandomForest`, `XGBoost`, `LightGBM`.
3. **Doğrulama Kümesinde Eşik Optimizasyonu:** Varsayılan `0.50` karar eşiği yerine yalnızca doğrulama kümesinde F1-Score'u maksimize eden eşik (`0.216`) seçilmiş ve test kümesine sabit uygulanmıştır.
4. **Açıklanabilir Yapay Zeka (XAI) ve Canlı Uygulama:** Model kararları **SHAP** (`KernelExplainer` ve `TreeExplainer`) ile yorumlanmış; ayrıca Python kaynak kodunu doğrudan **AST (Soyut Sözdizimi Ağacı)** ile analiz edip 21 metriği otomatik çıkaran **Streamlit** web uygulaması (`app.py`) geliştirilmiştir.

> **Model kapsamı:** `0.216` eşiği Raw FLAML karşılaştırma satırına aittir. Uygulamadaki KC1 tabanlı modül/CSV tahminleri SMOTE modelini ve `model_metadata.json` içindeki `0.2615` eşiğini kullanır. Python kodunun AST analizi ve CLI kalite kapısı ise Python veri setiyle eğitilmiş ayrı FLAML modelini kullanır; Python modelinin doğrulama eşiği `0.1665`'tir.
## 4. Deneysel Sonuçlar (Standart Test Kümesi)
- **En Yüksek F1-Score:** `0.5481` — **FLAML AutoML (SMOTE)** (`Recall: 0.5692`, `Precision: 0.5286`, `ROC-AUC: 0.8245`).
- **En Yüksek Recall & PR-AUC:** `Recall: 0.7385` (`%73.9` hatalı modül yakalama), `PR-AUC: 0.5742`, `F1: 0.5424` — **FLAML AutoML (Raw + Doğrulama Eşik Optimizasyonu, eşik=0.216)**.
- **En Yüksek ROC-AUC:** `0.8321` — **AutoGluon (SMOTE)** (`F1: 0.5036`, `Recall: 0.5385`).
- **Klasik Modellerle Kıyaslama:** AutoML çerçeveleri (AutoGluon ve FLAML), varsayılan klasik modellere (`LogisticRegression F1: 0.3182`, `XGBoost Raw F1: 0.4330`, `RandomForest Raw F1: 0.4554`) göre hem ayrım gücünde hem de azınlık sınıf yakalama dengesinde belirgin üstünlük sağlamıştır.
- **Tekrarsız (Deduplicated) Deney:** 897 tekrarlanan satır temizlendiğinde test ROC-AUC `0.6177` seviyesine inmiştir; bu durum tekrarlı satırların eğitim ve test arasına sızarak başarıyı iyimserleştirebildiğini göstermektedir.
- **Çapraz Proje Genelleme (Cross-Project Defect Prediction):** KC1'de eğitilen model hiç yeniden eğitilmeden (zero-shot) diğer NASA projelerinde test edilmiştir (`results/cross_project_results.csv`):
  - **NASA KC2 (522 C++ modülü — aynı dil):** `ROC-AUC: 0.7363`, `Recall: 0.8318`, `F1: 0.4672` (güçlü genelleme).
  - **NASA JM1 (10.885 C modülü — farklı dil/alan):** `ROC-AUC: 0.5665`, `Recall: 0.6757`, `F1: 0.3311` (alan kayması / domain shift etkisi).
- **Effort-Aware (`PofB@20`) & Maliyet Duyarlı İş Değeri:** Kod satırlarının yalnızca `%20`'si incelenerek gerçek hataların **`%38.8`**'i yakalanmaktadır (`Popt: 0.685`, rastgele sıralamanın yaklaşık 2 katı). Hata kaçırma/inceleme maliyet oranı `5:1` iken modüllerin sadece `%20.6`'sını inceleyerek toplam maliyette **`%40.9`** tasarruf (`10:1` oranında **`%56.0`** tasarruf) sağlanmıştır.
- **Olasılık Kalibrasyonu (`results/calibration_comparison_kc1.csv`):** SMOTE sonrası ham model ortalama `%20.2` hata riski tahmin ederken (gerçek oran `%15.4`), `val_raw` üzerinde uygulanan **Isotonic** kalibrasyon Brier skorunu `0.1097 → 0.1039` (**%5.3 iyileşme**), ECE hatasını `0.0991 → 0.0421` seviyesine indirmiş; **Platt (Sigmoid)** kalibrasyon ise ROC-AUC'yi koruyarak (`0.8245`) Log Loss değerini `0.5003 → 0.3727` düzeyine düşürmüştür.

## 5. Açıklanabilirlik (SHAP) Bulguları ve Sonuç
Hem AutoGluon hem FLAML SHAP analizlerinde yazılım modüllerindeki hata riskini en çok tetikleyen metrikler **Halstead hata tahmini (`b`)**, **kod satır sayısı (`loc`, `lOCode`)**, **benzersiz/toplam operand sayıları (`uniq_Opnd`, `total_Opnd`)**, **çevrimsel karmaşıklık (`v(g)`)** ve **dallanma sayısı (`branchCount`)** olarak öne çıkmıştır. Geliştirilen Streamlit uygulaması (`app.py`), yazılım ekiplerinin doğrudan Python kodu yapıştırarak veya CSV yükleyerek yüksek riskli modülleri önceliklendirmesine olanak tanır.
