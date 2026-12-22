# Python fonksiyonlarında hata riski tahmini

## Öz

Bu çalışma, yazılım incelemesinde önceliklendirme için statik kod metriklerini, geçmiş değişiklikleri ve bir kod dil modelinin puanlarını karşılaştırır. NASA KC1 üzerinde temel deneyler yürütüldü. Ardından 16 açık kaynak Python projesinden 18.655 fonksiyon toplandı. Sonraki düzeltme commit’lerinde değişen fonksiyonlar pozitif etiket aldı. Karma bölmede FLAML’in kod ve süreç modeli 0,761 ROC-AUC ve 0,263 PR-AUC elde etti. Proje dışı değerlendirmede yalnızca satır sayısı 0,746 ortalama ROC-AUC ile güçlü bir temel oluşturdu. Süreç metriklerini proje içinde sıralamak, ham metriklere göre ortalama ROC-AUC’yi 0,002 artırdı. Fark için eşleştirilmiş Wilcoxon testi belirgin bir ayrım göstermedi. Seçilmiş 400 fonksiyonda Qwen2.5-Coder-7B’nin ROC-AUC değeri 0,519 oldu. Sonuçlar, bu veri ve protokolde basit karşılaştırma temellerinin korunmasının önemini gösterir.

## 1. Giriş

Kod inceleme zamanı sınırlı olduğunda riskli fonksiyonları önce incelemek yararlı olabilir. Satır sayısı, karmaşıklık ve geçmiş değişiklikler gibi ölçümler bu sıralamayı destekleyebilir. Önceki çalışmalar, proje dışına model aktarımının güç olabildiğini ve NASA veri kümelerinde kaynak ile ön işleme kararlarının sonuçları etkileyebildiğini belirtir [1, 2]. Değişiklik geçmişinden elde edilen ölçümler de kalite güvencesi çalışmalarında kullanılmıştır [3].

Bu çalışmada üç soru ele alınır. Statik metrikler yalnızca satır sayısına göre ne kadar katkı sağlar? Geçmiş değişiklikleri eklemek proje dışı ve zamansal değerlendirmede yararlı mıdır? Kodun kendisini gören bir dil modeli aynı örnekleri ne kadar iyi sıralar?

## 2. Veri ve yöntem

### 2.1. Veri kaynakları

OpenML üzerinden alınan NASA KC1, 2.109 modül ve 21 sayısal metrik içerir. Pozitif sınıfta 326 modül bulunur. Ham veride 897 birebir tekrar satırı saptandı. Tekrarsız deney ayrıca raporlandı. Bölmeler ve örnek sayıları değiştiği için skor farkının tamamını tekrarlara bağlamak mümkün değildir.

Python veri seti 16 açık kaynak projenin 2021 başındaki sürümlerinden üretildi. Test ve dokümantasyon dosyaları gibi kapsam dışı dosyalar ayıklandı. Fonksiyonlar için 21 kod metriği çıkarıldı. Sonraki dört yılın düzeltme commit’lerinde değişen fonksiyonlar pozitif etiket aldı. Commit seçimi mesaj anahtar sözcüklerine ve toplu değişiklik filtrelerine dayanır. Bu etiket, fonksiyonun kesin olarak hatalı olduğunu kanıtlamaz. Veri setinde 1.244 pozitif örnek vardır.

Süreç özellikleri snapshot öncesindeki iki yıldan hesaplanan fonksiyon değişikliği, düzeltme, yazar ve dosya değişikliği sayılarıdır. Proje ve snapshot commit bilgileri veri özetinde saklanır.

### 2.2. Karşılaştırmalar

Karma deneyde verinin %20’si test için ayrıldı. Kalan bölüm eğitim ve doğrulama için bölündü. Eşikler doğrulamada seçildi. FLAML [4], klasik modeller ve yalnızca LOC sıralaması karşılaştırıldı. Proje dışı değerlendirmede her proje sırayla test için ayrıldı. ROC-AUC ve ortalama kesinlik olarak hesaplanan PR-AUC proje bazında özetlendi.

Zaman deneyinde 2019 snapshot’ının iki yıllık etiket penceresiyle eğitim yapıldı. 2021 snapshot’ı ve sonraki iki yıllık pencere test için kullanıldı. Havuz ve proje içi sonuçlar ayrı değerlendirildi. Aynı fonksiyonun iki snapshot’ta bulunması ve proje bileşimi, sonuçların yorumunda dikkate alınmalıdır.

Ek deneyde süreç metrikleri her projenin kendi dağılımında yüzdelik sıraya dönüştürüldü. Dengeli lojistik regresyonla kod, ham süreç ve sıralanmış süreç özellikleri proje dışı düzende karşılaştırıldı. Test projesinin etiketsiz özellik dağılımı bu dönüşümde kullanıldı. Dolayısıyla yöntem, hedef projedeki fonksiyonların topluca erişilebilir olduğunu varsayar. Ölçekleme her eğitim katında yalnızca eğitim verisine uyarlandı.

### 2.3. Dil modeli

Qwen2.5-Coder-7B-Instruct [5], karma test kümesinden seçilen 100 pozitif ve 300 negatif fonksiyona 0 ile 100 arasında risk puanı verdi. Aynı fonksiyonlar için LOC ve FLAML puanları kullanıldı. Ayrıca FLAML ile dil modeli sıralamalarının ortalaması değerlendirildi. ROC-AUC farkı için 2.000 örneklemeli satır düzeyinde bootstrap güven aralığı hesaplandı.

## 3. Bulgular

### 3.1. Temel deneyler

KC1’de FLAML SMOTE modelinin test ROC-AUC değeri 0,8245, F1 değeri 0,5481 oldu. Tekrarsız deneyde ROC-AUC 0,6177 olarak raporlandı. Bu sonuçlar veri hazırlama kararlarının ayrıntılı kaydını gerekli kılar [1]. Python koduna uygulanan KC1 modelinin ROC-AUC değeri 0,673 oldu ve model fonksiyonların %67,5’ini eşik üstünde işaretledi. Python için ayrı model eğitilmesi bu kullanım farkını ele aldı.

### 3.2. Python sonuçları

| Karma test yöntemi | ROC-AUC | PR-AUC |
| --- | ---: | ---: |
| Yalnızca LOC | 0,7280 | 0,1733 |
| FLAML kod | 0,7443 | 0,2022 |
| FLAML kod ve süreç | 0,7614 | 0,2632 |

Proje dışı değerlendirmede ortalama ROC-AUC, LOC için 0,746, FLAML kod için 0,739 ve FLAML kod ile süreç için 0,730 oldu. Kod ile LOC arasındaki eşleştirilmiş fark için Wilcoxon p değeri 0,632 idi. Bu bulgu iki yöntemin eşdeğer olduğunu kanıtlamaz.

2019 verisiyle 2021 havuz testinde kod ve süreç kullanan lojistik regresyon 0,7438 ROC-AUC ve 0,1097 PR-AUC elde etti. Aynı testte LOC 0,7184 ROC-AUC ve 0,0863 PR-AUC sağladı. Proje içi zaman deneyinde LOC ortalama ROC-AUC değeri 0,740 oldu. Bu değerlendirme yeterli pozitif ve negatif örneği bulunan projeleri içerdi.

### 3.3. Süreç metriklerinin sıralanması

16 proje üzerindeki ortalama ROC-AUC, yalnızca kod için 0,7414, ham süreç eklendiğinde 0,7404 ve sıralanmış süreç eklendiğinde 0,7426 oldu. Sıralanmış ve ham süreç arasındaki proje bazlı farkların ortalaması 0,0023, iki taraflı Wilcoxon p değeri 0,910 idi. PR-AUC ortalaması ham süreçte 0,2278 ve sıralanmış süreçte 0,2384 oldu. Bu deney belirgin bir ROC-AUC iyileşmesi göstermedi.

### 3.4. Dil modeli karşılaştırması

| 400 fonksiyonluk seçilmiş örnek | ROC-AUC | PR-AUC |
| --- | ---: | ---: |
| LOC | 0,7298 | 0,4794 |
| FLAML kod | 0,7266 | 0,4583 |
| Qwen2.5-Coder-7B | 0,5187 | 0,2582 |
| FLAML ve Qwen sıralama ortalaması | 0,6924 | 0,3912 |

Qwen 311 fonksiyona 20 puan verdi. Qwen ile FLAML ROC-AUC farkının satır düzeyindeki %95 bootstrap aralığı −0,2787 ile −0,1325 arasındaydı. Bu sonuç yalnızca kullanılan model, istem ve örnek için geçerlidir.

## 4. Tartışma ve sınırlılıklar

Karma bölmede süreç bilgisi yarar sağlarken proje dışı değerlendirmede aynı kazanç görülmedi. Projeler arasındaki geliştirme alışkanlıkları ve dosya büyüklükleri metrik dağılımlarını değiştirebilir. Proje içi sıralama bu farkların bir bölümünü azaltmayı amaçladı. Ölçülen küçük ROC-AUC farkı, yöntemi genel bir iyileştirme olarak önermek için yeterli değildir.

Etiketleme, commit mesajı ve değişen fonksiyon adlarının eşleşmesine bağlıdır. Yeniden adlandırılan fonksiyonlar kaçabilir, düzeltme sırasında değişen sağlam fonksiyonlar pozitif etiket alabilir. Karma bölmede benzer fonksiyonlar farklı kümelere düşebilir. Proje dışı ve zaman deneyleri bu riskin farklı yönlerini değerlendirir.

Dil modeli örneğinde pozitif oranı %25’tir. Bu oran tüm Python veri setinin %6,7 oranından farklıdır ve PR-AUC karşılaştırmalarını etkiler. Fonksiyonların proje içinde ilişkili olması satır düzeyindeki bootstrap aralığının belirsizliği tam yansıtmasını engelleyebilir. Modelin ön eğitim verisinde açık kaynak projelerin bulunup bulunmadığı bilinmemektedir. Daha fazla model ve proje ile bağımsız değerlendirme gerekir.

## 5. Sonuç

Kod ve süreç metrikleri karma bölmede yararlı risk sıralamaları üretti. Proje dışı koşullarda LOC güçlü bir karşılaştırma temeli olarak kaldı. İnceleme aracı, Python fonksiyonlarını önceliklendirmek için kullanılabilir. Eşikler ve başarı oranları yeni projelerde yeniden değerlendirilmelidir.

## Tekrar üretim

Depodaki README kurulum adımlarını içerir. Python deneyleri için src/train_python_defects.py, zaman deneyi için src/temporal_eval.py, normalizasyon için src/process_normalization_eval.py kullanılır. Qwen deneyinin isteğe bağlı bağımlılıkları requirements-llm-local.txt dosyasındadır. Sonuç tabloları results/python ve results/llm altında saklanır.

## Kaynakça

1. Shepperd, M., Song, Q., Sun, Z. ve Mair, C. (2013). Data Quality: Some Comments on the NASA Software Defect Data Sets. IEEE Transactions on Software Engineering. [DOI](https://doi.org/10.1109/TSE.2013.11)
2. Zimmermann, T., Nagappan, N., Gall, H., Giger, E. ve Murphy, B. (2009). [Cross-project Defect Prediction: A Large Scale Experiment on Data vs. Domain vs. Process](https://thomas-zimmermann.com/publications/files/zimmermann-esecfse-2009.pdf).
3. Kamei, Y. ve diğerleri (2013). [A Large-Scale Empirical Study of Just-In-Time Quality Assurance](https://sail.cs.queensu.ca/data/pdfs/TSE_ALarge-ScaleEmpiricalStudyOfJust-in-TimeQualityAssurance.pdf). IEEE Transactions on Software Engineering.
4. Wang, C., Wu, Q., Weimer, M. ve Zhu, E. (2021). [FLAML: A Fast and Lightweight AutoML Library](https://proceedings.mlsys.org/paper_files/paper/2021/file/1ccc3bfa05cb37b917068778f3c4523a-Paper.pdf). MLSys.
5. Hui, B. ve diğerleri (2024). [Qwen2.5-Coder Technical Report](https://arxiv.org/abs/2409.12186).
