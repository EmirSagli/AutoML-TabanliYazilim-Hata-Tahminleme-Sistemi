# Sunum akışı

Sunumun düzenlenebilir dosyası [AutoML_Hata_Tahminleme_Sunumu.pptx](AutoML_Hata_Tahminleme_Sunumu.pptx) içindedir. Slaytların konuşmacı notlarında kaynaklar ve demo ipuçları bulunur.

1. **Kapak** — Proje adı ve dersin AutoML ile yazılım kalite konuları.
2. **Araştırma sorusu** — Kod metrikleriyle risk sıralamasının amacı.
3. **Veri kaynakları** — NASA KC1 ve 16 Python projesi, etiketlerin nasıl üretildiği.
4. **Değerlendirme** — Karma bölme, proje dışı ve zaman tabanlı testlerin farkları.
5. **KC1** — Tekrar satırları ve tekrarsız deneyin sonuçları. Deney düzenleri farklı olduğu için skor farkını tek bir nedene bağlamayın.
6. **Python sonuçları** — LOC, FLAML kod ve FLAML kod ile süreç modellerinin ROC-AUC ve PR-AUC karşılaştırması.
7. **Genelleme** — Proje dışı ve zaman sonuçları. Süreç sıralaması deneyinde ham sürece göre ortalama ROC-AUC farkı 0,0023 oldu.
8. **Qwen** — 400 fonksiyonda Qwen, FLAML ve LOC karşılaştırması. Örneğin pozitif oranı %25.
9. **Canlı kullanım** — Streamlit’te Python kod analizi ve CLI kalite kapısı.
10. **Sınırlılıklar** — Commit etiketleri, örnek seçimi ve yeni projelere genelleme.
11. **Sonuç** — LOC temelini koruma ve yeni projelerde ölçüm yapma önerileri.

## Demo

Depo kökünde `streamlit run app.py` komutunu çalıştırın. Canlı kod analizi sekmesine bir Python fonksiyonu yapıştırın ve risk açıklamasını gösterin. Komut satırı demosu için `python src/quality_gate.py src/ --top 5` kullanın.
