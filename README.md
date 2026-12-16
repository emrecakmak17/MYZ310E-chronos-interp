# Chronos biliyor mu, kullanıyor mu? Bir zaman serisi foundation model'inde mekanik yorumlanabilirlik

MYZ 310E – Fizikte Makine Öğrenmesi, Güz 2026 · Muhammed Emre Çakmak

## Araştırma sorusu
Amazon'un **Chronos** modeli gibi zaman serisi foundation model'leri, finans gibi riskin önemli olduğu alanlarda tahmin için kullanılıyor.
Önceki çalışmalar (Pandey vd., 2025) trend, volatility (oynaklık) ve mean reversion (ortalamaya dönüş) gibi kavramların
Chronos'un hidden representation'ından (gizli temsil) **lineer olarak okunabildiğini** gösterdi. Ama okunabilen bilgi, **kullanılan** bilgi demek değil.

**Soru:** Chronos bu üç kavramı içeride biliyor mu, ve tahmin yaparken bu bilgiyi gerçekten kullanıyor mu? Kullanıyorsa, hangi bileşen?

## Yöntem
Sentetik seriler (AR(1), random walk, drift'li random walk) kullanılıyor, çünkü doğru tahmin teoriden belli: reversion slope = ρ^h, aralık ∝ σ√h, eğim = drift.
Model: `amazon/chronos-t5-tiny` (8M parametre, 4 encoder katmanı × 4 attention head); Deneme 15'te ayrıca chronos-t5-small (46M), base (200M) ve large (710M).

| Adım | Soru | Yöntem | Kontroller |
|---|---|---|---|
| 1. Davranış | Model nerede hata yapıyor? | Tahmini teoriyle karşılaştırma | Seviye, standardizasyon |
| 2. Probe (correlation) | Bilgi içeride okunuyor mu? | Lineer probe, katman katman | Karışık etiket, rastgele ağırlıklı model, veri tavanı |
| 3. Steering (manipulation) | Yön tahmini değiştirmeye yeterli mi? | h ← h + λd | Aynı büyüklükte rastgele yön |
| 4. Concept erasure (termination) | Model bu bilgiye muhtaç mı? | INLP ile yönleri çıkarma | Rastgele yön çıkarma |
| 5. Head ablation (bottom-up) | Hangi bileşen? | 16 encoder head'ini tek tek kapatma | mean ve zero ablation, 3 seed |
| 6. Attention pattern | O bileşen neye bakıyor? | Attention ağırlıkları | Düzgün dağılım |
| 7. Gerçek veri | O bileşen gerçek piyasada ne işe yarıyor? | 5 gerçek seride k0h2 ablation | Komşu head (k0h1) ablation |
| 8. Activation patching + hafıza | Ortalamaya dönüş bilgisi nereden geliyor? Model büyüyünce değişiyor mu? | Son K değeri ortak serilerle head / katman yamalama ve K taraması; 4 model boyutu | Başka bir random walk'tan yama (head ve katman başına) |
| 9. Gerçek veride hafıza | Gerçek serilerde model geçmişin ne kadarını kullanıyor? | Aynı pencereyi 200 / 100 / 40 / 20 / 10 günlük geçmişle tahmin; 4 model boyutu | Gürültü tabanı (aynı girdi, farklı örnekleme) |

Adım 2–4 Representation Engineering'in (Zou vd., 2023) correlation / manipulation / termination çerçevesine karşılık geliyor.

## Ana bulgular
- **Davranış:** Model kolay durumlarda doğru, zor durumlarda sistematik olarak yanlış: ρ = 0.9'da ortalamaya dönüşü küçümsüyor (30 adım sonra eğim 0.80, teori 0.04), yüksek oynaklıkta riski küçümsüyor (σ = 4'te doğru aralığın %66'sı), güçlü trendi küçümsüyor. Bu hatalar tokenizasyondan kaynaklanmıyor (Deneme 1–5).
- **Probe:** Üç kavram da encoder'da okunuyor: ρ %95.7 (veri tavanında), σ %99.5 (rastgele model %75), drift %73 (veri tavanı %76) (Deneme 6, 8, 9).
- **Causal test, iki farklı tablo:**
  - **ρ:** steering ile tahmin teoriye çekilebiliyor (yeterli), ama bilgi çıkarılınca model yine ortalamaya dönüyor (gerekli değil) (Deneme 7, 10; 5 seed).
  - **σ:** steering aralığı doğru genişliğe getiriyor (yeterli), bilgi çıkarılınca yüksek riskte aralık çöküyor (gerekli). Model σ'yu kullanıyor ama yetersiz ölçekliyor: 3.4×, teori 4× (Deneme 11).
  - Probe bu iki kavramı ayırt edemedi; ancak causal test ayırdı. **Okunabilmek, kullanılmak demek değil.**
- **Mekanik:** Encoder'daki 16 head'den **katman 0, head 2** kapatılınca model ortalamaya teorideki hızla dönüyor (slope 0.59 → 0.35) ve oynaklığa daha güçlü tepki veriyor (3.36 → 4.39): iki hatanın ortak bir bileşeni (Deneme 12). Bu head son değere değil, **yakın komşularına** bakan yerel bir head (ortalama uzaklık 8 token); 16 head'de yerellik ile ablation etkisi korelasyonlu (Spearman 0.68–0.74, p < 0.005) (Deneme 13).
- **Gerçek veri:** SPY, AAPL, BIST 100, EUR/USD ve VIX'te k0h2 kapatılınca %10–90 aralığının kapsaması %70–74'ten %41–61'e düşüyor (model aşırı emin); komşu head'i kapatmak etkisiz. Sentetik veride hataya katkı yapan head, gerçek veride **risk kalibrasyonu için gerekli** (Deneme 14).
- **Etkin hafıza:** Son K değeri aynı, geçmişi farklı (ortalamaya dönen ya da random walk) serilerle: model ortalamaya dönüşe büyük ölçüde **son ~10–20 değere** bakarak karar veriyor (K = 20'de geçmişin etkisi 0.88 → 0.07). Bu, ρ = 0.9'daki hatayı açıklıyor. Activation patching'de bilgi tek bir head'de değil, dağınık (en büyük tek head %12) (Deneme 15).
- **Model boyutu:** Etkin hafıza tiny, small, base ve large'da (8M → 710M) **aynı**: ~10–20 adım. Bilginin yeri değişiyor: small ve base'de tüm head'lere dağınık (tüm attention birlikte r = 0.73 / 0.88, kontrol ≈ 0), large'da %96'sı **katman 0'da**, ama o katmanın 16 head'inin hiçbiri tek başına yetmiyor (Deneme 15, `results/figures/exp15c_model_comparison.png`).
- **Gerçek veride hafıza:** SPY, AAPL, BIST 100 ve EUR/USD'de 100 günden eski geçmiş doğruluğa katkı vermiyor; 20 güne inince hata %10–20 artıyor. Büyük modeller kısa geçmişe daha az duyarlı. VIX'te 200 günlük ortalamaya dönüş, geçmiş kısalınca **artıyor** (large: 0.17 → 0.31): model uzun dönem seviyesini kullanmıyor (Deneme 16).

## Dosyalar
| Dosya | Deneme | Ne yapıyor |
|---|---|---|
| `run_experiment.py` | 1–5 | Davranış: mean reversion, oynaklık, trend tahminleri (başta `ACTIVE` seçilir) |
| `probe.py` | 6 | ρ için katman katman lineer probe |
| `causal.py` | 7 | ρ steering + INLP (tek seed) |
| `probe_concepts.py` | 8–9 | σ ve drift için probe (`ACTIVE = "volatility"` / `"trend"`) |
| `causal_seeds.py` | 10 | Deneme 7, 5 seed ile |
| `steer_volatility.py` | 11 | σ steering + INLP, 3 seed |
| `head_ablation.py` | 12 | 16 encoder head'i için mean / zero ablation, 3 seed |
| `attn_pattern.py` | 13 | Head'lerin attention deseni (yerellik, son değerlere odak, entropi) |
| `real_data.py` | 14 | Gerçek piyasa verisinde (yfinance) k0h2 ablation: hata ve kapsama |
| `activation_patching.py` | 15 | Hafıza taraması + head başına activation patching (varsayılan tiny; `python activation_patching.py small` / `base` / `large`) |
| `compare_models.py` | 15 | Dört modelin sonuç dosyalarından karşılaştırma grafiği (hafıza + patching) |
| `real_data_memory.py` | 16 | Gerçek veride hafıza: aynı pencereyi 200 / 100 / 40 / 20 / 10 günlük geçmişle tahmin (varsayılan tiny; `python real_data_memory.py small` / `base` / `large`) |
| `colab_run.ipynb` | 15–16 | small / base / large çalıştırmaları için Google Colab (GPU) defteri |

Grafikler `results/figures/`, sayılar `results/` klasörüne kaydedilir. Gerçek fiyat verisi `data/` klasöründe (Deneme 14'te Yahoo Finance'ten indirildi). Bazı script'ler birbirinin fonksiyonlarını kullanır (`causal.py`, `steer_volatility.py`, `head_ablation.py`, `attn_pattern.py`); hepsi aynı klasörde çalıştırılmalı.

## Çalıştırma
1. `requirements.txt` içindeki paketleri kur (PyCharm: *Settings → Project → Python Interpreter*, ya da `pip install -r requirements.txt`).
2. İlgili dosyayı çalıştır (PyCharm: sağ tık → Run). Ayarlar her dosyanın başındaki `CONFIG` sözlüğünde.
3. Büyük modeller (small / base / large) 8 GB RAM'li bir bilgisayarda belleği dolduruyor; bunlar `colab_run.ipynb` ile Google Colab GPU'sunda çalıştırıldı.

## Kayıtlar
- [`notes/experiment_log.md`](notes/experiment_log.md): her denemenin hipotezi, değişikliği, sonucu, yorumu ve sınırlamaları (Deneme 1–16).
- [`presentation/sunum.pdf`](presentation/sunum.pdf): Sunum I slaytları (22 slayt).
- [`notes/papers.md`](notes/papers.md): okunan 10 makalenin notları ve projeye bağlantıları.

## Sınırlamalar
Deneme 1–14 sadece Tiny'de; sentetik veride 3–5 seed, gerçek veride tek seed. Müdahaleler encoder'da; decoder ve cross-attention henüz incelenmedi. Trend için causal test yapılmadı.
Deneme 13'teki yerellik bulgusu 16 head üzerinde bir korelasyon; Deneme 15'te patching bu ilişkiyi hiçbir model boyutunda doğrulamadı.
large'da katman 0'daki etkinin "head'ler birlikte kodluyor" mu yoksa "çıktının büyüklüğü residual'ı baskılıyor" mu olduğu ayrılamadı.
Deneme 16'da geçmişi kısaltmak Chronos'un ölçeğini de değiştiriyor; tahmin farkının bir kısmı bundan gelebilir.

## Sonraki adımlar
large'da katman 0'ın iç yapısı · Deneme 16'yı ölçek sabitlenerek tekrarlamak · decoder cross-attention ablation · trend için causal test.

## Kaynaklar
1. Ansari vd. (2024). *Chronos: Learning the Language of Time Series.* TMLR. arXiv:2403.07815
2. Pandey vd. (2025). *On the Internal Semantics of Time-Series Foundation Models.* NeurIPS 2025 workshop. arXiv:2511.15324
3. Wiliński vd. (2025). *Exploring Representations and Interventions in Time Series Foundation Models.* ICML 2025. arXiv:2409.12915
4. Elazar, Ravfogel, Jacovi, Goldberg (2021). *Amnesic Probing.* TACL. arXiv:2006.00995
5. Ravfogel vd. (2020). *Null It Out: Iterative Nullspace Projection (INLP).* ACL. arXiv:2004.07667
6. Hewitt & Liang (2019). *Designing and Interpreting Probes with Control Tasks.* EMNLP. arXiv:1909.03368
7. Zhang & Nanda (2024). *Towards Best Practices of Activation Patching.* ICLR. arXiv:2309.16042
8. Makelov vd. (2024). *Is This the Subspace You Are Looking For?* ICLR. arXiv:2311.17030
9. Bao vd. (2026). *Universal Redundancies in Time Series Foundation Models.* ICML 2026. arXiv:2602.01605
10. Michel, Levy & Neubig (2019). *Are Sixteen Heads Really Better than One?* NeurIPS. arXiv:1905.10650
11. Zou vd. (2023). *Representation Engineering: A Top-Down Approach to AI Transparency.* arXiv:2310.01405
12. Meng vd. (2022). *Locating and Editing Factual Associations in GPT (ROME).* NeurIPS. arXiv:2202.05262

Makalelerin notları ve projeye bağlantıları: [`notes/papers.md`](notes/papers.md).

Kod iskeleti Claude (Anthropic) yardımıyla yazıldı; deney tasarımı, çalıştırma ve yorum bana ait.
