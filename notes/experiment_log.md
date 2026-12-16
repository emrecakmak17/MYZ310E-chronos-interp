# Deney günlüğü

Model: `amazon/chronos-t5-tiny` · context = 200 · horizon = 30 · her değer için 30 seri · 50 örnek yol · seed = 0
Not: Her değer için sadece 30 seri var; 0.1 civarındaki farklar gürültü olabilir. Belirsizlik aralıkları henüz hesaplanmadı.

---

## Deneme 1 – exp1_baseline – mean reversion, μ = 100
- **Hipotez:** Chronos AR(1) serilerinde ortalamaya dönüşü doğru tahmin eder (reversion slope ≈ ρ^h).
- **Değişen:** İlk çalıştırma.
- **Sonuç (reversion slope, h = 1 / 10 / 30):**
  | ρ | model | teori |
  |---|---|---|
  | 0.0 | 0.02 / −0.10 / −0.09 | 0 / 0 / 0 |
  | 0.5 | 0.46 / 0.01 / 0.20 | 0.50 / 0 / 0 |
  | 0.9 | 0.98 / 0.71 / 0.80 | 0.90 / 0.35 / 0.04 |
  | 1.0 | 1.01 / 1.04 / 1.05 | 1 / 1 / 1 |
- **Yorum:** Hızlı dönüş (ρ ≤ 0.5) ve random walk doğru. **Yavaş dönüşte (ρ = 0.9) model seriyi neredeyse random walk gibi tahmin ediyor.**
- **Sonraki adım:** Chronos makalesi (Bölüm 5.7) seviye büyük, varyans küçükken token hassasiyetinin düştüğünü söylüyor. μ = 100, σ = 1'de bin genişliği ≈ 0.73. Hipotez: sorun tokenizasyon.

## Deneme 2 – exp2_mu10 – seviye 100 → 10
- **Hipotez:** Hassasiyet 10 kat artarsa ρ = 0.9 tahmini teoriye yaklaşır.
- **Değişen:** μ = 10.
- **Sonuç (ρ = 0.9):** 0.93 / 0.58 / 0.52 (teori 0.90 / 0.35 / 0.04), ortalama mutlak hata 0.341.
- **Yorum:** Biraz iyileşti ama hâlâ teoriden çok uzak. Tokenizasyon tek sebep gibi görünmüyor.
- **Sonraki adım:** Hassasiyet sorununu tamamen ortadan kaldır (standardizasyon).

## Deneme 3 – exp3_standardize – seri modele verilmeden önce standardize edildi
- **Hipotez:** Sorun tokenizasyonsa, standardizasyon ρ = 0.9'u düzeltir (Chronos yazarlarının önerdiği çözüm).
- **Değişen:** preprocess = standardize (μ = 100).
- **Sonuç:**
  | ρ | model | teori | ort. mutlak hata |
  |---|---|---|---|
  | 0.0 | −0.00 / −0.00 / −0.01 | 0 / 0 / 0 | 0.012 |
  | 0.5 | 0.50 / 0.09 / 0.05 | 0.50 / 0 / 0 | 0.075 |
  | 0.9 | 0.96 / 0.70 / 0.62 | 0.90 / 0.35 / 0.04 | 0.407 |
  | 1.0 | 1.00 / 0.97 / 0.91 | 1 / 1 / 1 | 0.046 |
- **Yorum:** ρ = 0 ve 0.5 en iyi hâline geldi, ama **ρ = 0.9 düzelmedi.** Hipotez reddedildi: **sorun tokenizasyonda değil, modelin kendisinde.** Ayrıca random walk'u (ρ = 1) uzun vadede hafifçe ortalamaya dönüyormuş gibi tahmin ediyor: model ρ = 0.9 ile 1'i iki yönden birbirine yaklaştırıyor.
- **Sonraki adım:** Model içeride ρ = 0.9 ile 1'i ayırt edebiliyor mu? (Probe.) Ediyorsa, bilgi var ama kullanılmıyor mu? (Amnesic probing / steering.)

## Deneme 4 – exp4_volatility – farklı σ'lı random walk'lar
- **Hipotez:** %10–%90 tahmin aralığı teorideki gibi σ√h ile genişler (oran ≈ 1).
- **Değişen:** Kavram = volatility, σ = 0.5, 1, 2, 4 (μ = 100, standardizasyon yok).
- **Sonuç (aralık genişliği / teorik genişlik, h = 1 / 10 / 30):**
  | σ | model | ort. mutlak hata |
  |---|---|---|
  | 0.5 | 1.04 / 1.09 / 1.16 | 0.099 |
  | 1.0 | 0.89 / 0.97 / 1.07 | 0.030 |
  | 2.0 | 0.86 / 0.80 / 0.81 | 0.176 |
  | 4.0 | 0.89 / 0.72 / 0.66 | 0.280 |
- **Yorum:** σ = 1'de neredeyse kusursuz. **Oynaklık arttıkça aralıklar fazla dar:** σ = 4'te 30 adım sonra gerçek riskin sadece ~%66'sını gösteriyor. Düşük oynaklıkta ise biraz fazla geniş. Model tahmin ettiği oynaklığı "orta bir değere" doğru çekiyor gibi. **Güvenilirlik açısından kritik: model riski tam da riskin yüksek olduğu durumda küçümsüyor.** (σ = 0.5'teki fazla genişlik kısmen tokenizasyondan olabilir: bin genişliği ≈ 0.73 > σ.)
- **Sonraki adım:** Standardizasyonla tekrar et (tokenizasyon etkisini ayır); volatility probe'u.

## Deneme 5 – exp5_trend – drift'li random walk
- **Hipotez:** Model tahmininde adım başına eğim ≈ drift.
- **Değişen:** Kavram = trend, drift = 0, 0.05, 0.1, 0.2.
- **Sonuç (adım başına eğim, h = 1 / 10 / 30):**
  | drift | model | ort. mutlak hata |
  |---|---|---|
  | 0 | 0.03 / 0.05 / 0.04 | 0.049 |
  | 0.05 | 0.03 / 0.05 / 0.05 | 0.007 |
  | 0.1 | 0.11 / 0.10 / 0.07 | 0.018 |
  | 0.2 | 0.19 / 0.14 / 0.12 | 0.068 |
- **Yorum:** Kısa vadede trend doğru. **Güçlü trendi uzun vadede küçümsüyor** (drift = 0.2'de 30 adımda ~%60'ı); Chronos makalesindeki gözlemle uyumlu. **Trend yokken küçük bir yukarı trend uyduruyor** (≈ 0.04): olası "desen halüsinasyonu", ama 30 seriyle gürültü de olabilir.
- **Sonraki adım:** Seri sayısını artır, birden fazla seed ile belirsizlik aralığı ver.

## Deneme 6 – exp6_probe – probing: model ρ'yu içeride biliyor mu?
- **Soru:** Davranışta ρ = 0.9 ile random walk'u ayıramayan model, içeride ayırt edebiliyor mu?
- **Yöntem:** Standardize edilmiş AR(1) serileri. Encoder'ın her katmanında token ortalaması alınmış hidden state üzerine lineer probe, 5-katlı çapraz doğrulama.
  - A) ρ ~ U(0, 1), 600 seri → ridge regresyon (R²)
  - B) ρ = 0.9 vs 1.0, 2 × 300 seri → logistic regresyon (doğruluk)
- **Kontroller:** karışık etiket (Hewitt & Liang), embedding katmanı, rastgele ağırlıklı aynı mimari, veri tavanı (ham veriden klasik AR(1) tahmini).
- **Sonuç:**
  | | R² (ρ) | Doğruluk 0.9 / 1 |
  |---|---|---|
  | Embedding | 0.00 | 0.55 |
  | Katman 1 | 0.90 ± 0.02 | 0.957 ± 0.02 |
  | Katman 2 | 0.92 ± 0.01 | 0.957 ± 0.02 |
  | Katman 3 | 0.93 ± 0.01 | 0.955 ± 0.02 |
  | Katman 4 | 0.94 ± 0.00 | 0.957 ± 0.02 |
  | Karışık etiket (tüm katmanlar) | ≈ −0.02 | ≈ 0.46–0.50 |
  | Rastgele ağırlıklı model (tüm katmanlar) | ≈ −0.01 | ≈ 0.54 |
  | Veri tavanı (klasik AR(1)) | – | 0.955 ± 0.02 |
  | Şans | – | 0.50 |
- **Yorum:** Eğitilmiş Chronos'un encoder'ı ρ = 0.9 ile random walk'u **klasik istatistiksel tahmin kadar iyi** (veri tavanında) ayırt ediyor, bunu **ilk katmanda** yapıyor. Kontrollerin hepsi şans seviyesinde: bilgi probe'un ezberinden ya da mimariden değil, **eğitimden** geliyor. Buna karşın davranışta (Deneme 3) model ρ = 0.9'u neredeyse random walk gibi tahmin ediyor.
  **→ Chronos yavaş mean reversion'ı içeride biliyor ama tahminde kullanmıyor (okunabilir ≠ kullanılır).**
- **Sınırlama:** Probe yalnızca encoder'a bakıyor. Tahmini decoder üretiyor; bilgi decoder'a aktarılırken kayboluyor ya da decoder onu görmezden geliyor olabilir.
- **Sonraki adım:** Causal test (Deneme 7, 10 ve 11'de yapıldı). (a) Encoder çıktısında ρ yönüne steering (Wiliński vd.) ve amnesic silme (INLP, Elazar vd.); kontrol: rastgele yön. (b) Decoder'da ρ okunabiliyor mu? Bilginin nerede kaybolduğunu bulmak.

## Deneme 7 – exp7_causal – causal test: encoder'daki ρ bilgisi tahmini etkiliyor mu?
- **Soru:** Encoder'da okunabilen ρ bilgisi decoder'ın tahminini nedensel olarak etkiliyor mu?
- **Yöntem:** Encoder çıktısına (decoder'ın cross-attention ile okuduğu temsil) hook ile müdahale. Standardize AR(1) serileri, 100 test serisi, 30 örnek yol. Yönler ayrı serilerden hesaplandı. Tüm koşullarda aynı örnekleme seed'i (eşleştirilmiş karşılaştırma).
  - A) **Steering** (Wiliński vd.): d = ort(ρ = 0.5) − ort(ρ = 1.0); ρ = 0.9 serilerinde her token'a λ·d eklendi.
  - B) **Amnesic silme** (Elazar vd.): INLP ile ρ'yu okuyan 20 lineer yön çıkarıldı; ρ = 0.5 serileri.
  - **Kontrol:** Aynı büyüklükte rastgele yön (A), aynı sayıda rastgele yön silme (B).
- **Sonuç A (ρ = 0.9, reversion slope h = 10 / h = 30; teori 0.35 / 0.04):**
  | λ | ρ yönü | rastgele yön |
  |---|---|---|
  | 0 | 0.51 / 0.37 | 0.51 / 0.37 |
  | 0.5 | 0.36 / 0.24 | 0.52 / 0.33 |
  | 1 | 0.25 / 0.18 | 0.53 / 0.29 |
  | 2 | 0.17 / 0.13 | 0.50 / 0.25 |
  | 4 | 0.16 / 0.12 | 0.21 / 0.18 |
- **Sonuç B (ρ = 0.5, reversion slope h = 1 / 10 / 30; teori 0.50 / 0 / 0):**
  | koşul | probe R² (ρ) | reversion slope |
  |---|---|---|
  | müdahale yok | 0.92 | 0.54 / 0.14 / 0.09 |
  | INLP (20 yön silindi) | **−0.06** | 0.39 / 0.07 / 0.05 |
  | rastgele 20 yön silindi | 0.92 | 0.53 / 0.14 / 0.11 |
- **Yorum:**
  - **Steering işe yarıyor ve yöne özgü:** ρ yönü eklendikçe tahmin ortalamaya doz-bağımlı olarak daha hızlı dönüyor; λ = 0.5'te h = 10 eğimi teoriye ulaşıyor (0.36 vs 0.35). Rastgele yön λ ≤ 2'de h = 10'u hiç değiştirmiyor. λ = 4'te rastgele yön de etki ediyor → çok büyük müdahale modeli genel olarak bozuyor, bu bölge yorumlanmamalı.
  - Düzeltme kısmi: h = 30 eğimi 0.37 → 0.12'ye iniyor ama teoriye (0.04) ulaşmıyor; eğrinin şekli tam ρ^h değil.
  - **Silme beklenen etkiyi yapmadı:** ρ bilgisi lineer olarak tamamen silindi (R² 0.92 → −0.06), ama model ortalamaya dönmeyi bırakmadı, hatta biraz daha hızlı döndü.
  - **Birlikte:** ρ yönü tahmini değiştirmeye **yeterli** (güçlendirilince decoder tepki veriyor), ama model bu yöne normal davranışında **muhtaç değil**. Bu, Deneme 6'daki "bilgi var ama kullanılmıyor" bulgusuyla tutarlı. Makelov vd.'nin uyarısı geçerli: bir yöne müdahale ile davranışı değiştirebilmek, modelin o yönü normalde kullandığını kanıtlamaz.
- **Sınırlamalar:** Tek seed, 100 seri; λ = 0'daki taban (0.51 / 0.37) Deneme 3'ten (0.70 / 0.62) farklı → örnekleme belirsizliği büyük, birden fazla seed ile güven aralığı gerekiyor. INLP havuzlanmış temsil üzerinde öğrenildi; token düzeyinde ya da doğrusal olmayan ρ bilgisi kalmış olabilir.
- **Sonraki adım:** Birden fazla seed; token düzeyinde INLP; decoder'da ρ'nun okunabilirliği.

## Deneme 8 – exp8_probe_volatility – probing: model oynaklığı (σ) içeride biliyor mu?
- **Hipotez:** Deneme 4'te model yüksek σ'da tahmin aralığını dar tutuyor (σ = 4'te gerçek riskin %66'sı). Ya σ'yı içeride ayırt edemiyor, ya da ρ'daki gibi biliyor ama kullanmıyor.
- **Değişiklik:** Deneme 6 protokolü, kavram σ. Random walk, seviye 100, **standardizasyon yok** (standardizasyon σ bilgisini silerdi). A) log σ regresyonu, σ ~ log-uniform(0.25, 4), 600 seri. B) σ = 2 vs 4 sınıflandırma, 300 + 300 seri. Kontroller: karışık etiket, embedding, **rastgele ağırlıklı model**, veri tavanı (farkların std'si).
- **Sonuç:**
  | katman | R² eğitilmiş | R² rastgele ağırlık | doğruluk eğitilmiş | doğruluk rastgele ağırlık |
  |---|---|---|---|---|
  | embedding | 0.745 | 0.741 | 0.763 | 0.750 |
  | katman 1 | 0.961 | 0.741 | 0.962 | 0.750 |
  | katman 2 | 0.982 | 0.741 | 0.987 | 0.750 |
  | katman 3 | 0.981 | 0.741 | 0.988 | 0.750 |
  | katman 4 | 0.982 | 0.741 | **0.995** | 0.748 |
  Veri tavanı: R² 0.996, doğruluk 1.000. Karışık etiket: R² ≈ −0.02, doğruluk 0.45–0.48.
- **Yorum:**
  - Rastgele ağırlıklı model bile log σ'yı R² 0.74 ile okuyor: standardize edilmemiş seride oynak seri daha çok farklı token'a düşüyor, bu token çeşitliliği öğrenme olmadan da ortalama vektöre yansıyor. **Bu yüzden asıl ölçü fark:** eğitilmiş encoder katmanları R²'yi 0.74 → 0.98, doğruluğu 0.75 → 0.995'e çıkarıyor. Bu artış öğrenilmiş bir temsil.
  - σ = 2 ile 4 içeride neredeyse kusursuz ayrılıyor, ama davranışta σ = 4'te aralık %34 dar. **Deneme 6 ile aynı tablo:** bilgi encoder'da var, tahmine tam yansımıyor.
- **Sınırlama:** Tek seed. Doğrusal probe; davranıştaki darlığın nedeni decoder'da ya da kuantizasyon aralığının ([-15, 15]) kuyrukları kesmesinde olabilir.

## Deneme 9 – exp9_probe_trend – probing: model trendi (drift) içeride biliyor mu?
- **Hipotez:** Deneme 5'te model güçlü trendi küçümsüyor (drift 0.2 → 0.12) ve trend yokken küçük bir trend uyduruyor (0.04). İçeride drift okunabiliyor mu?
- **Değişiklik:** Aynı protokol, kavram drift. σ = 1, seviye 100, standardizasyon yok. A) drift ~ U(0, 0.25) regresyonu. B) drift = 0 vs 0.1. Veri tavanı: farkların ortalaması (drift'in en iyi klasik tahmini).
- **Sonuç:**
  | katman | R² eğitilmiş | R² rastgele ağırlık | doğruluk eğitilmiş | doğruluk rastgele ağırlık |
  |---|---|---|---|---|
  | embedding | 0.318 | 0.305 | 0.597 | 0.593 |
  | katman 1 | 0.425 | 0.305 | 0.718 | 0.593 |
  | katman 2 | **0.478** | 0.305 | **0.727** | 0.593 |
  | katman 3 | 0.469 | 0.305 | 0.710 | 0.593 |
  | katman 4 | 0.456 | 0.305 | 0.702 | 0.593 |
  Veri tavanı: R² 0.527, doğruluk 0.763. Karışık etiket: R² ≈ −0.02, doğruluk 0.46–0.52.
- **Yorum:**
  - Veri tavanı düşük: 200 adımlık σ = 1 seride drift tahmininin standart hatası ≈ 1/√199 ≈ 0.07, yani drift = 0 ile 0.1 veriden bile ancak %76 ayrılabiliyor. Trend, doğası gereği gürültülü bir kavram.
  - Eğitilmiş encoder rastgele modelin üstüne çıkıyor (0.59 → 0.73) ve tavanın yakınına geliyor (%95'i). Yani model, verinin izin verdiği kadar trendi temsil ediyor. En iyi katman 2; sonra hafif düşüş.
  - Davranışla ilişkisi: drift'e dair belirsizlik büyük olduğu için tahmini sıfıra doğru çekmek kısmen makul (shrinkage). Ama drift = 0.2 (≈ 3 standart hata) veriden açıkça okunabilirken 0.12'ye çekilmesi bundan fazlası; bu kısım yine "biliyor ama tam kullanmıyor" ile tutarlı.
- **Sınırlama:** Tek seed. Trend için causal test (steering) yapılmadı.

## Deneme 10 – exp10_causal_seeds – Deneme 7, 5 seed ile
- **Hipotez:** Deneme 7 tek seed'di ve λ = 0 tabanı Deneme 3'ten farklıydı; sonuçlar örnekleme şansı olabilir.
- **Değişiklik:** Aynı protokol, 5 seed (0–4). Her seed'de yön verisi, test serileri, rastgele yön, INLP verisi ve tahmin örneklemesi yeniden çekildi. λ = 4 çıkarıldı (Deneme 7'de rastgele yön de etkiliydi, yorumlanamaz).
- **Sonuç A (ρ = 0.9, reversion slope h = 10 / h = 30, ortalama ± std; teori 0.35 / 0.04):**
  | λ | ρ yönü | rastgele yön |
  |---|---|---|
  | 0 | 0.58 ±0.05 / 0.44 ±0.05 | 0.58 ±0.05 / 0.44 ±0.05 |
  | 0.5 | 0.44 ±0.04 / 0.30 ±0.03 | 0.62 ±0.07 / 0.46 ±0.10 |
  | 1 | 0.30 ±0.03 / 0.19 ±0.02 | 0.65 ±0.10 / 0.46 ±0.15 |
  | 2 | 0.16 ±0.02 / 0.11 ±0.03 | 0.68 ±0.14 / 0.48 ±0.23 |
- **Sonuç B (ρ = 0.5, reversion slope h = 1 / 10 / 30; teori 0.50 / 0 / 0):**
  | koşul | probe R² (ρ) | slope |
  |---|---|---|
  | müdahale yok | 0.93 | 0.53 ±0.01 / 0.09 ±0.03 / 0.07 ±0.03 |
  | INLP (20 yön) | **−0.05** ±0.01 | 0.38 ±0.07 / 0.11 ±0.07 / 0.06 ±0.03 |
  | rastgele 20 yön | 0.93 | 0.47 ±0.05 / 0.09 ±0.03 / 0.07 ±0.02 |
  Eşleştirilmiş fark (INLP − normal, h = 1): −0.15 ±0.07.
- **Yorum:**
  - Steering sonucu sağlam: ρ yönü eğimi doz-bağımlı ve küçük std ile düşürüyor; rastgele yön düşürmüyor. **Düzeltme:** Deneme 7'deki "λ = 0.5'te teoriye ulaşıyor" seed 0'a özgüydü; ortalamada teori (0.35) λ = 0.5 ile 1 arasında geçiliyor.
  - Silme sonucu sağlam: ρ bilgisi her seed'de tamamen siliniyor ama model ortalamaya dönmeyi bırakmıyor (h = 10, 30 değişmiyor). Nüans: h = 1'de model teoriden uzaklaşıp daha hızlı dönüyor (0.53 → 0.38; rastgele silme 0.47). ρ bilgisi dönmenin kendisi için gerekli değil, ama ilk adımın kalibrasyonunda küçük bir rolü var.
- **Sınırlama:** 5 seed, 100 seri; λ = 0 tabanı (0.58) Deneme 3'ten (0.70) hâlâ farklı (farklı seri sayısı ve örnek sayısı).

## Deneme 11 – exp11_steer_volatility – causal test: encoder'daki σ bilgisi tahmin aralığını etkiliyor mu?
- **Hipotez:** Deneme 8'de σ encoder'da %99.5 okunuyordu. ρ'daki gibi "yeterli ama gerekli değil" mi?
- **Değişiklik:** Deneme 7 protokolünün σ versiyonu. Seviye 100, standardizasyon yok, 3 seed. A) Steering: d = ort(σ = 4) − ort(σ = 2), σ = 2 serilerine λ·d. B) INLP: log σ'yu okuyan 20 yön silindi; σ = 1 ve σ = 4 serilerinde aralık ölçüldü. Metrik: aralık oranı = %10–%90 genişliği / (2·1.2816·σ·√h), teori 1.
- **Sonuç A (σ = 2, aralık oranı h = 10 / h = 30):**
  | λ | σ yönü | rastgele yön |
  |---|---|---|
  | 0 | 0.81 ±0.01 / 0.80 ±0.02 | 0.81 / 0.80 |
  | 0.5 | **0.95** ±0.01 / **0.94** ±0.01 | 0.80 / 0.79 |
  | 1 | 1.14 ±0.01 / 1.13 ±0.03 | 0.79 / 0.78 |
  | 2 | 1.63 ±0.04 / 1.59 ±0.08 | 0.79 / 0.78 |
  Referans: müdahalesiz σ = 4 serilerinin aralığı (σ = 2 teorisine göre) 1.62 / 1.56.
- **Sonuç B (h = 10 / h = 30):**
  | koşul | probe R² (log σ) | oran σ = 1 | oran σ = 4 | genişlik σ4/σ1 (teori 4) |
  |---|---|---|---|---|
  | müdahale yok | 0.98 | 0.92 / 0.97 | 0.78 / 0.75 | 3.39 / 3.12 |
  | INLP (20 yön) | **−0.06** | 0.97 / 0.93 | **0.47 / 0.43** | **1.96 / 1.86** |
  | rastgele 20 yön | 0.98 | 0.89 / 0.92 | 0.73 / 0.70 | 3.31 / 3.05 |
- **Yorum:**
  - **Steering çok temiz:** σ yönü aralığı doz-bağımlı genişletiyor; λ ≈ 0.5'te aralık teoriye ulaşıyor (0.81 → 0.95). Rastgele yön λ = 2'de bile hiçbir şey yapmıyor. Küçük bir müdahale "yüksek riskte riski küçümseme" hatasını düzeltiyor.
  - **Silme davranışı bozuyor (ρ'dan farklı!):** σ bilgisi silinince yüksek oynaklıklı serinin aralığı çöküyor (σ = 4 oranı 0.78 → 0.47), σ4/σ1 ölçeklemesi 3.4'ten 2.0'a iniyor. Rastgele silme etkisiz. σ = 1 serisi etkilenmiyor: INLP temsili eğitim verisinin merkezine (σ ≈ 1) çektiği için beklenen bu.
  - **Sonuç:** σ yönü hem **yeterli** hem (kısmen) **gerekli** → model σ bilgisini normalde gerçekten kullanıyor. Ölçekleme silindikten sonra 1'e değil 2'ye iniyor: σ bilgisinin bir kısmı başka yerden geliyor (muhtemelen decoder'ın kendi ürettiği token'lar ya da doğrusal olmayan bilgi).
  - **ρ ile karşılaştırma:** ρ bilgisi okunuyor ama model ona muhtaç değil; σ bilgisi okunuyor ve model ona muhtaç. σ'daki hata "kullanmamak" değil, **yetersiz ölçeklemek** (σ4/σ1 = 3.4, teori 4).
- **Sınırlama:** 3 seed. Müdahalesiz aralık oranları Deneme 4'ten ~0.1 farklı (σ = 4: 0.75 vs 0.66; farklı seriler, 30 vs 50 örnek yol). Bu yüzden karşılaştırmalar aynı deney içinde, eşleştirilmiş yapıldı.

## Deneme 12 – exp12_head_ablation – hangi attention head ortalamaya dönüşü ve oynaklığı işliyor?
- **Hipotez:** Şimdiye kadar representation düzeyindeydik. Mekanik soru: bu davranışı hangi bileşen üretiyor? Encoder'daki 16 head'i (4 katman × 4 head) tek tek kapatıp davranış değişimini ölç (Michel vd., 2019).
- **Değişiklik:** Head çıktısı (SelfAttention.o'ya giren vektörün dilimi) forward_pre_hook ile değiştirildi. **mean ablation** (ana yöntem: head çıktısı referans serilerdeki ortalamasıyla değiştirilir) ve **zero ablation** (kontrol). Ölçümler: ρ = 0.9 reversion slope (h = 10, teori 0.35) ve aralık ölçeklemesi σ4/σ1 (h = 10, teori 4). İlk çalıştırma (12a): 2 seed, 60 seri, 30 örnek. Doğrulama (12b): 3 seed, 100 seri, 50 örnek; eşleştirilmiş fark ve seed'ler arası std.
- **Sonuç (12b):** Müdahalesiz slope 0.594, ölçekleme 3.36. Gürültü (seed'ler arası): slope ±0.036, ölçekleme ±0.10.
  | head | mean abl. Δslope | zero abl. Δslope | mean abl. Δölçekleme | zero abl. Δölçekleme |
  |---|---|---|---|---|
  | **katman 0, head 2** | **−0.158 ±0.01** | **−0.241 ±0.01** | **+1.028 ±0.26** | +0.228 ±0.09 |
  | katman 1, head 2 | −0.107 ±0.04 | −0.075 ±0.01 | +0.091 | −0.482 |
  | katman 2, head 2 | −0.085 ±0.01 | −0.119 ±0.02 | +0.215 | +0.058 |
  | katman 0, head 3 | −0.013 | +0.001 | +0.274 | +0.960 |
  | katman 2, head 0 | −0.034 | −0.062 | −0.284 | −0.196 |
  Diğer head'lerde |Δslope| ≤ 0.085.
- **Yorum:**
  - **Katman 0, head 2 öne çıkıyor:** İki yöntemde, üç seed'de ve ilk çalıştırmada (12a: −0.14 / −0.20) aynı yönde. Etki, gürültünün 4–7 katı. Bu head kapatılınca model ortalamaya **daha hızlı** dönüyor: zero ablation'da slope 0.594 → 0.353, yani neredeyse tam teoride (0.35). Oynaklığa tepkisi de artıyor (mean ablation: ölçekleme 3.36 → 4.39, teori 4'ü bile aşıyor).
  - **Yorum:** Bu head tahmini "kalıcılığa" çekiyor gibi: random walk'a yakın, dar aralıklı tahmin yönünde bir etki. Deneme 1 ve 4'teki iki hatanın (yavaş dönüş, dar aralık) ortak bir bileşeni olabilir.
  - **Finans açısından önemli nüans:** Gerçek fiyatlar random walk'a çok yakın. Bu head gerçek veride yararlı bir ön kabul (prior) olabilir; sentetik AR(1)'de ise hataya yol açıyor. Yani "kötü head" değil, bizim test ettiğimiz rejime uymayan bir varsayım. Michel vd. de bazı head'ler kapatılınca performansın arttığını raporluyor.
  - **Geri kalan etki dağıtık:** Diğer head'lerin etkisi küçük. Ölçeklemede birçok head anlamlı ama küçük etki gösteriyor, bazılarında mean ve zero ablation farklı yön veriyor (katman 0 head 3, katman 1 head 2). Bu, zero ablation'ın modeli dağılım dışına itmesiyle tutarlı; ölçeklemede mean ablation'a güveniyoruz.
- **Sınırlama:** Sadece encoder self-attention; decoder ve cross-attention head'leri test edilmedi. Head'in **ne yaptığı** (hangi token'lara baktığı) henüz incelenmedi. 3 seed.
- **Sonraki adım:** Katman 0 head 2'nin attention pattern'ine bakmak (son token'lara mı odaklanıyor?). Decoder cross-attention head ablation (Michel vd.: en kritik bileşen). Gerçek fiyat verisinde bu head kapatılınca tahmin kötüleşiyor mu?

## Deneme 13 – exp13_attn_pattern – katman 0, head 2 neye bakıyor?
- **Hipotez:** k0h2 tahmini random walk'a çektiğine göre belki son değere bakıyor ("son değeri kopyala").
- **Değişiklik:** Müdahale yok; encoder attention ağırlıkları okundu (eager attention). Standardize AR(1) ρ = 0.9 ve random walk, 100 seri. Her head için: son 5 değere giden attention payı, attention ağırlıklı ortalama uzaklık |i − j|, aynı değere (± 2 bin) odak (rastgele beklentiye oran), entropi. Karşılaştırma: düzgün dağılımda son 5 pay = %2.5, uzaklık ≈ 67, entropi = 5.30.
- **Sonuç (AR(1) ρ = 0.9):**
  | head | son 5 değere | ort. uzaklık | aynı değer (×) | entropi |
  |---|---|---|---|---|
  | **k0h2** | %2.0 | **8.2** | 1.03 | 3.00 |
  | k1h2 | %2.3 | 9.1 | 1.84 | 3.13 |
  | k2h2 | %2.4 | 9.2 | 2.09 | 3.14 |
  | k3h2 | %1.3 | 5.5 | 2.32 | 2.20 |
  | k0h0 | %1.6 | 30.4 | **22.88** | 3.31 |
  | diğerleri | %1.4–2.9 | 29–60 | 1.1–3.8 | 2.5–4.8 |
  Random walk'ta tablo benzer (k0h2: uzaklık 8.9, entropi 3.05).
- **Head ablation ile birleştirme (Deneme 12b, 16 head):** Ortalama attention uzaklığı ile Δslope arasında güçlü korelasyon: mean ablation Spearman ρ = 0.68 (p = 0.004), zero ablation ρ = 0.74 (p < 0.001). Uzaklığı < 10 olan 4 head'in (hepsi "h2" sütunu) ortalama Δslope'u −0.10, diğer 12 head'inki −0.01.
- **Yorum:**
  - Hipotez **yanlış çıktı:** k0h2 son değere özel olarak bakmıyor (%2.0, düzgünden bile az).
  - k0h2 bir **yerel (local) head:** her token, yaklaşık ±8 komşusuna bakıyor (e^3 ≈ 20 token'a yayılmış). Yani serinin yerel bir hareketli ortalamasını (local smoothing) hesaplıyor gibi.
  - **Mekanik hikâye (hipotez):** Yerel head'ler "seri şu an nerede" bilgisini öne çıkarıyor; bu kalıcılık (persistence) demek, yani random walk'a benzer tahmin. Uzak bakan (global) head'ler ise serinin uzun dönem ortalamasını görebiliyor; ortalamaya dönüş için gereken bilgi bu. Yerel head'ler kapatılınca denge globale kayıyor ve model ortalamaya daha hızlı dönüyor.
  - Bu bir korelasyon (16 head), nedensellik değil; ama ablation (nedensel) + attention pattern (betimsel) birlikte tutarlı bir tablo veriyor.
  - Yan bulgu: k0h0 bir **"aynı değeri bul" head'i** (23× rastgele beklenti); bir tür eşleştirme / kopyalama head'i.
- **Sınırlama:** Ortalama attention davranışı tam açıklamaz (head'in yazdığı vektör de önemli). Korelasyon 16 head üzerinde.
- **Sonraki adım:** Global head'leri (k0h3, k3h3) kapatınca ters etki (daha yavaş dönüş) bekleniyor; activation patching ile yerel → global bilgi akışını izlemek.

## Deneme 14 – exp14_real_data – k0h2 gerçek piyasa verisinde ne yapıyor?
- **Hipotez:** k0h2 sentetik veride tahmini random walk'a ve dar aralığa çekiyor. Gerçek fiyatlar random walk'a yakın olduğu için bu head gerçek veride yararlı olabilir; kapatılınca tahmin kötüleşmeli. Ortalamaya dönen bir seride (VIX) ise kapatmak tahmini iyileştirebilir.
- **Değişiklik:** Gerçek günlük kapanış verisi (yfinance, 2012–2025): SPY (S&P 500 ETF), AAPL, XU100.IS (BIST 100), EURUSD=X, ^VIX. Her seride 60 rastgele pencere, 200 gün geçmiş → 10 gün sonrası. Dört koşul: normal, k0h2 mean ablation, k0h2 zero ablation, k0h1 mean ablation (kontrol). Metrikler: göreli hata (MAE / "son değeri tekrar et" tahmininin MAE'si; < 1 daha iyi), %10–90 aralığının kapsaması (ideal %80). Tek seed.
- **Sonuç, kapsama:**
  | seri | normal | k0h2 mean | k0h1 mean (kontrol) |
  |---|---|---|---|
  | SPY | %74.0 | %53.5 | %75.0 |
  | AAPL | %73.2 | %58.3 | %70.5 |
  | BIST 100 | %71.8 | %54.2 | %70.2 |
  | EUR/USD | %70.3 | %61.2 | %70.5 |
  | VIX | %69.5 | %51.3 | %70.7 |
  k0h2 zero ablation'da kapsama %41–54 (SPY 41, AAPL 43, BIST 53, EUR/USD 43, VIX 54). Yani k0h2 kapatılınca (iki yöntemle) kapsama %41–61.
- **Sonuç, göreli hata:** Normalde 0.96–1.08 (model son değer tahminine ancak yetişiyor). k0h2 zero ablation 5 serinin 5'inde kötüleştiriyor (1.11–1.29). **Ama kontrol head (k0h1 mean) de hatayı ±0.07 oynatıyor** (ör. EUR/USD 1.07 → 1.14, AAPL 1.08 → 1.03); yani mean ablation'daki küçük farklar gürültü düzeyinde, BIST'teki +0.26 hariç. k0h2 mean ablation SPY (0.964 → 1.066) ve BIST (0.995 → 1.261) için belirgin kötüleştiriyor, diğer üç seride fark küçük. VIX'te kapatmak iyileştirmiyor; normal model de VIX'te son değerden kötü (1.08).
- **Yorum:**
  - Hipotezin ilk kısmı **destekleniyor:** k0h2 gerçek veride **risk kalibrasyonu için gerekli.** Kapatılınca model 5 seride de aşırı emin oluyor (kapsama 10–33 puan düşüyor); kontrol head'i etkisiz.
  - Model gerçek veride de riski hafifçe küçümsüyor (%70–74 < %80): sentetikteki oynaklık bulgusuyla tutarlı.
  - VIX hipotezi **desteklenmedi:** k0h2'yi kapatmak ortalamaya dönen gerçek seride tahmini düzeltmiyor. Model VIX'in ortalamaya dönüşünü de kullanmıyor gibi (sentetikteki ρ = 0.9 hatasıyla tutarlı).
  - Nüans: sentetikte k0h2 kapatılınca σ = 4 / σ = 1 aralık **oranı** artıyordu; burada aralıkların **mutlak** genişliği daralıyor. İkisi farklı ölçüler, çelişmiyor.
  - AI safety dersi: sentetik testte "hatalı" görünen bir bileşen gerçek veride gerekli olabilir; bir bileşeni kapatmadan önce gerçek veride test etmek gerekiyor.
- **Sınırlama:** Tek seed, seri başına 60 pencere. Hatadaki küçük farklar (≈ 0.03) gürültü olabilir; kapsamadaki düşüş kontrol head'inde görülmediği için daha sağlam. Sadece Tiny model.
- **Sonraki adım:** Birden çok seed; daha büyük Chronos modellerinde aynı head yapısı var mı; activation patching ile yerel → global bilgi akışı.

## Deneme 15 – exp15 / exp15b / exp15c_activation_patching – ortalamaya dönüş bilgisi nereden geliyor?
- **Hipotez:** Deneme 13'e göre yerel head'ler (k0h2) tahmini kalıcılığa çekiyor, uzun dönem ortalamayı uzağa bakan head'ler görüyor. Doğruysa, ortalamaya dönen bir serinin head çıktıları random walk'un tahminine yamalandığında, uzağa bakan head'ler ortalamaya dönüşü geri getirmeli (r büyük), yerel head'ler getirmemeli (r ≈ 0).
- **Yöntem:** `activation_patching.py`. Temiz seri (geçmişi AR(1), ρ = 0.5) ve bozuk seri (random walk); bozuğun tahmininde tek bir head'in çıktısı temizdeki çıktıyla değiştirilir. Geri kazanım r = (slope_bozuk − slope_yamalı) / (slope_bozuk − slope_temiz). Kontrol: aynı head'i başka bir random walk'tan yamalamak (doğru tasarımda r ≈ 0). Ölçü: h = 10'da bağlam ortalamasına dönüş eğimi (0 = döner, 1 = kalıcı). Tiny, 3 seed, seri başına 100 seri.
- **v1 (exp15) – tasarım hatası, kontrol yakaladı:** Temiz ve bozuk seri aynı şoklarla üretildi ama son değerleri farklıydı. Temiz slope 0.06, bozuk 0.91. Tek head'lerde |r| ≤ 0.09; 16 head birlikte r = 0.90, **ama kontrol de 0.98.** Yani etki ortalamaya dönüş bilgisinden değil, "seri şu an nerede" bilgisinin bozulmasından geliyordu. (Bu sürümde attention uzaklığı yanlış ölçekte yazdırılıyordu; Spearman etkilenmedi.)
- **v2 (exp15b) – son 20 değer ortak:** Üç serinin son 20 değeri birebir aynı (token'lar %100 aynı), sadece geçmişleri farklı. **Temiz slope 0.83, bozuk 0.91:** geçmişin 180 değerini tamamen değiştirmek tahmini neredeyse hiç değiştirmiyor. Fark küçük olduğu için r'ler gürültülü (gürültü eşiği 0.80, güvenilir head yok).
- **v3 (exp15c) – hafıza taraması + 5 değer ortak:**

  | Ortak son değer K | 0 | 5 | 10 | 20 | 40 | 80 |
  |---|---|---|---|---|---|---|
  | Geçmiş AR(1) ise slope | 0.04 | 0.17 | 0.55 | 0.83 | 0.87 | 0.88 |
  | Geçmiş random walk ise slope | 0.92 | 0.92 | 0.90 | 0.90 | 0.92 | 0.92 |
  | Geçmişin etkisi (fark) | 0.88 | 0.74 | 0.35 | 0.07 | 0.05 | 0.04 |

  Patching (K = 5): temiz 0.17, bozuk 0.91, fark 0.75. Kontrol temiz (ortalama |r| 0.03, gürültü eşiği 0.11).

  | | head 0 | head 1 | head 2 | head 3 |
  |---|---|---|---|---|
  | katman 0 | −0.02 | **+0.12** | +0.08 | −0.00 |
  | katman 1 | −0.00 | +0.09 | −0.08 | −0.06 |
  | katman 2 | +0.01 | +0.02 | +0.05 | −0.05 |
  | katman 3 | +0.02 | +0.03 | −0.01 | +0.04 |

  (3 seed ortalaması; std ≤ 0.02.) Katman katman: k0 0.10, k1 0.16, k2 0.03, k3 0.09. 16 head birlikte 0.95, kontrol 0.98 (yorumlanmıyor). Attention uzaklığı–r Spearman +0.04 (p = 0.88).
- **Yorum:**
  - **Hafıza:** Model ortalamaya dönüp dönmeyeceğine büyük ölçüde **son ~10–20 değere** bakarak karar veriyor; son 10 değer ortakken geçmişin etkisi yarıya, son 20 değer ortakken neredeyse sıfıra iniyor. Yavaş ortalamaya dönüşü (ρ = 0.9) random walk'tan ayırmak uzun bir geçmiş gerektirdiği için, bu kısa etkin hafıza Deneme 1–3'teki ana hatayı (ρ = 0.9'da dönüşü küçümseme) açıklıyor ve Deneme 13'teki yerel head'lerle tutarlı.
  - **Patching:** Ortalamaya dönüş bilgisi tek bir head'de değil; hiçbir head %12'den fazlasını taşımıyor, katmanlara da dağılmış (Deneme 12 ve Michel vd. ile tutarlı). Hipotezin "uzağa bakan head'ler ortalamayı taşıyor" kısmı **desteklenmedi** (Spearman ≈ 0).
  - Kontrolün önemi: v1'deki r = 0.90, kontrol olmasaydı "16 head bilgiyi taşıyor" diye yanlış yorumlanacaktı.
- **Sınırlama:** Ortak son kısım random walk'tan alındığı için son değerler bir "rejim değişikliği" gibi okunabilir; doğru ifade "model son ~20 değere çok, uzak geçmişe az ağırlık veriyor". Tüm head'leri birlikte yamalamak modeli alışık olmadığı bir duruma soktuğu için yorumlanmadı. Sadece tiny.
- **Sonraki adım:** Aynı deney chronos-t5-small ve base'de: model büyüdükçe etkin hafıza uzuyor mu, bilgi hâlâ dağınık mı?

## Deneme 15 (devam) – exp15c_activation_patching_small / _base / _large / _large_k0 – model büyüdükçe ne değişiyor?
- **Soru:** (1) Etkin hafıza model büyüdükçe uzuyor mu? (2) Ortalamaya dönüş bilgisi büyük modellerde de dağınık mı?
- **Yöntem:** Aynı script ve ayarlar (v3: K = 5, 3 seed, 100 seri, 50 örnek yol), model komut satırından seçildi (`python activation_patching.py small`). 8 GB RAM'li Mac'te small bile belleği doldurduğu için (20 seri × 50 yol aynı anda) small/base/large Google Colab GPU'sunda çalıştırıldı (`colab_run.ipynb`); büyük modellerde aynı anda işlenen seri sayısı küçültüldü (small 4, base 2, large 2), sonuçlar bundan etkilenmez. Yeni: her katman için kontrol (başka random walk'tan yama).
  - small (46M, 6 katman × 8 head): head başına patching + kontrol. T4, 49 dk.
  - base (200M, 12 × 12): head başına patching, head kontrolü yok (144 head; süre). L4, 134 dk. (İlk T4 çalıştırması oturum kesildiği için yarıda kaldı; hafıza taraması aynı sayıları verdi.)
  - large (710M, 24 × 16): head başına patching yok (384 head), sadece hafıza taraması + katman katman. A100, 83 dk.
  - large_k0 (takip): large'da etki katman 0'da toplandığı için sadece o katmanın 16 head'i tek tek, kontrolüyle. A100, 49 dk.
  - Karşılaştırma grafiği: `compare_models.py` → `results/figures/exp15c_model_comparison.png`.
- **Sonuç 1 – hafıza model boyutuyla değişmiyor:**

  | Geçmişin etkisi, K = | 0 | 5 | 10 | 20 | 40 | 80 |
  |---|---|---|---|---|---|---|
  | tiny (8M) | 0.88 | 0.74 | 0.35 | 0.07 | 0.05 | 0.04 |
  | small (46M) | 0.86 | 0.70 | 0.33 | 0.08 | 0.05 | 0.05 |
  | base (200M) | 0.86 | 0.72 | 0.39 | 0.05 | 0.00 | 0.01 |
  | large (710M) | 0.85 | 0.71 | 0.42 | 0.05 | −0.00 | 0.01 |

  (Seed'ler arası std ≤ 0.02.) Model ~90 kat büyüdü; dördü de son ~10–20 değere bakıyor. base'in T4 ve L4 çalıştırmaları birebir aynı sayıları verdi (tekrarlanabilirlik).
- **Sonuç 2 – patching (K = 5; geri kazanım r, 3 seed ortalaması):**

  | | temiz / bozuk slope | en büyük tek head | en büyük tek katman (kontrolü) | tüm head'ler (kontrolü) |
  |---|---|---|---|---|
  | tiny | 0.17 / 0.91 | 0.12 (k0h1) | 0.16 (k1; kontrol yok) | 0.95 (0.98, yorumlanamaz) |
  | small | 0.15 / 0.88 | 0.05 (k0h6; kendi kontrolü 0.07) | 0.07 (0.05) | **0.73 (0.01)** |
  | base | 0.09 / 0.86 | 0.03 (k11h11; güvenilir head yok) | 0.02 (−0.01) | **0.88 (0.06)** |
  | large | 0.07 / 0.88 | — (k0'da 16 head'in hepsi \|r\| ≤ 0.01, kontrolleri ≈ 0) | **0.96 (k0; 0.02)** | **0.99 (0.03)** |

  Attention uzaklığı–r Spearman: small −0.16 (p = 0.29), base −0.13 (p = 0.12), large k0 +0.19 (p = 0.47).
- **Yorum:**
  - **Hafıza:** Kısa etkin hafıza ölçekle düzelmiyor; Deneme 1–3'teki "yavaş ortalamaya dönüşü random walk sanma" hatası büyük modellerde de beklenir. (Bu, Chronos ailesi için; eğitim verisi ve hedefi aynı.)
  - **Bilgi nerede:** Küçük modellerde (small, base) hiçbir head ya da katman tek başına anlamlı değil, ama tüm attention birlikte bilginin %73–88'ini taşıyor: dağınık. small'da "güvenilir" görünen k0h6'nın kendi kontrolü (başka random walk'tan yama) en az onun kadar büyük; yani o head'i bozmak genel bir etki, ortalamaya dönüş bilgisi değil. (Bu yüzden script'e "kendi kontrolünü de geçmeli" şartı eklendi.)
  - **large'da farklı bir yapı:** Etkinin %96'sı **katman 0'ın attention'ında**, diğer 23 katman tek başına sıfır. Ama katman 0'ın içinde hiçbir head tek başına bir şey yapmıyor; sadece 16'sı birlikte. Yani "mean reversion head'i" yok; ilk katman, geçmişin özetini toplu olarak çıkarıyor.
  - Uzağa bakan head'lerin ortalamayı taşıdığı hipotezi hiçbir modelde desteklenmedi.
- **Sınırlama:** large'da 0.96'nın iki açıklaması ayrılamadı: (a) katman 0'ın 16 head'i bilgiyi birlikte kodluyor (birinin eksiğini diğerleri kapatıyor), (b) katman 0 attention çıktısının büyüklüğü residual akımı baskılıyor, yamalamak pratikte residual'ı değiştiriyor. Ayırmak için katman 0 çıktısının normuna ve head alt kümelerine bakmak gerekir. base'de head başına kontrol, large'da (k0 dışında) head başına patching yok. Sadece encoder self-attention; MLP ve decoder yamalanmadı (small'da tüm head'ler birlikte 0.73: kalan kısım muhtemelen MLP/residual yolundan).
- **Sonraki adım:** Gerçek veride hafıza (Deneme 16): aynı pencereyi 200 / 100 / 40 / 20 / 10 günlük geçmişle tahmin etmek.

## Deneme 16 – exp16_real_data_memory (tiny / small / base / large) – gerçek veride hafıza
- **Soru:** Deneme 15'teki kısa etkin hafıza (~10–20 adım) gerçek fiyat serilerinde de geçerli mi? Model büyüdükçe değişiyor mu? VIX gibi ortalamaya dönen bir seride uzun dönem ortalaması tahmine giriyor mu?
- **Yöntem:** `real_data_memory.py`. Deneme 14'ün verisi ve pencereleri (SPY, AAPL, BIST 100, EUR/USD, VIX; seri başına 60 pencere, 200 gün geçmiş, 10 gün tahmin). Aynı pencere modele son K günle verildi, K = 200 / 100 / 40 / 20 / 10. Ölçüler (h = 10, medyan tahmin): (1) tahmin farkı D = |medyan_K − medyan_200| / (σ_gün·√10), gürültü tabanı = aynı girdiyi farklı örnekleme seed'iyle çalıştırmak; (2) 200 günlük ortalamaya dönüş β; (3) göreli hata = MAE / naive MAE. Dört model, Colab A100, toplam ~12 dk.
- **Sonuç:**

  | (5 serinin ortalaması) | gürültü | D, K = 100 | 40 | 20 | 10 |
  |---|---|---|---|---|---|
  | tiny | 0.16 | 0.25 | 0.34 | 0.48 | 0.38 |
  | small | 0.15 | 0.24 | 0.32 | 0.46 | 0.38 |
  | base | 0.16 | 0.22 | 0.29 | 0.38 | 0.32 |
  | large | 0.16 | 0.26 | 0.30 | 0.35 | 0.34 |

  | Göreli hata (4 fiyat serisi) | K = 200 | 100 | 40 | 20 | 10 |
  |---|---|---|---|---|---|
  | tiny | 1.04 | 1.02 | 1.09 | 1.18 | 1.14 |
  | small | 1.02 | 0.98 | 1.08 | 1.21 | 1.14 |
  | base | 1.01 | 0.98 | 1.04 | 1.10 | 1.08 |
  | large | 1.04 | 0.99 | 1.04 | 1.10 | 1.08 |

  | VIX: 200 günlük ortalamaya dönüş β | tam geçmiş (200 gün) | son 20 gün |
  |---|---|---|
  | tiny | 0.02 | 0.49 |
  | small | 0.15 | 0.40 |
  | base | 0.27 | 0.30 |
  | large | 0.17 | 0.31 |

  Fiyatlarda β tam geçmişle −0.10 ile −0.01 arası (fiyat ortalamaya dönmez; beklenen).
- **Yorum:**
  - **Gerçek veride hafıza biraz daha uzun ama yine sınırlı:** 100 günden kısaltınca tahmin gürültünün 1.5 katı kadar değişiyor, 20 güne inince 2–3 katı. Doğruluk açısından 100 gün, 200 gün kadar iyi (hatta biraz daha iyi); 200 → 100 arasındaki geçmiş işe yaramıyor. 20 güne inince hata %10–20 artıyor.
  - **Model büyüdükçe uzun geçmişe daha az bağımlı:** geçmiş 20 güne kısalınca tahminin değişmesi tiny/small'da 0.46–0.48, base/large'da 0.35–0.38; hatadaki artış da büyük modellerde yarı yarıya. Büyük modeller daha uzun hafıza kullanmıyor; kısa geçmişle de benzer tahmin üretiyor. Deneme 15 ile tutarlı.
  - **VIX:** Uzun dönem ortalamasına dönüş, geçmiş kısalınca **artıyor** (tiny 0.02 → 0.49, large 0.17 → 0.31). Model VIX'in 200 günlük seviyesini uzun geçmişten çıkarıp kullanmıyor; ortalamaya dönüş eğilimi son günlerdeki hareketten geliyor ve uzun geçmişi görmek onu zayıflatıyor. Sentetik veride gördüğümüz "yavaş ortalamaya dönüşü küçümseme" hatasının gerçek veri karşılığı.
- **Sınırlama:** Geçmişi kısaltmak, Chronos'un ölçekleme sabitini (bağlamın ortalama büyüklüğü) de değiştiriyor; D'nin bir kısmı hafızadan değil ölçek değişiminden gelebilir (Deneme 15'te ölçek eşitlenmişti, burada eşitlenmedi). 60 pencere, tek seed; D ve β seri bazında gürültülü (ör. tiny VIX β, K = 100'de −0.12). β basit bir doğrusal ölçü.
- **Sonraki adım:** Ölçeği sabitleyerek tekrar (kısa bağlamı tam bağlamın ölçeğiyle tokenize etmek); VIX'te daha fazla pencere.

---

## Genel özet
- Chronos Tiny **hızlı mean reversion'ı, orta oynaklığı ve zayıf trendi** doğru tahmin ediyor.
- Üç sistematik hata: (1) **yavaş mean reversion'ı random walk sanıyor**, (2) **yüksek oynaklıkta riski küçümsüyor**, (3) **güçlü trendi uzun vadede küçümsüyor.**
- Deneme 1–3 zinciri gösterdi ki (1) tokenizasyon kaynaklı değil.
- **Deneme 6 (probe):** Model ρ = 0.9 ile random walk'u içeride veri tavanında (%95.7) ayırt ediyor; kontroller şans seviyesinde. **Bilgi encoder'da var, tahmine yansımıyor.**
- **Deneme 7 → 10 (causal, ρ, 5 seed):** ρ yönünü güçlendirmek tahmini teoriye doğru düzeltiyor, rastgele yön etkisiz → **yeterli**. ρ'yu silmek ortalamaya dönmeyi bozmuyor (sadece ilk adımı hafif kaydırıyor) → model normalde bu yöne **muhtaç değil**.
- **Deneme 8–9 (probe, diğer iki kavram):** σ encoder'da neredeyse kusursuz okunuyor (doğruluk 0.995, rastgele model 0.75). Drift verinin izin verdiği kadar okunuyor (0.73, tavan 0.76, rastgele model 0.59). **Üç kavramın üçü de encoder'da temsil ediliyor.**
- **Deneme 11 (causal, σ):** σ yönü aralığı genişletiyor (λ ≈ 0.5'te teoride), rastgele yön etkisiz → **yeterli**. σ silinince yüksek oynaklıkta aralık çöküyor → **gerekli**. Model σ'yu kullanıyor ama yetersiz ölçekliyor.
- **Ana sonuç:** Okunabilirlik kullanımı göstermiyor; iki kavram iki farklı tablo veriyor. ρ: okunuyor, yeterli, gerekli değil. σ: okunuyor, yeterli, gerekli. Probe tek başına bu farkı göremezdi; ancak causal test gösterdi.
- **Deneme 12 (head ablation, mekanik):** 16 encoder head'inden **katman 0, head 2** iki davranışı birden etkiliyor: sıfırlanınca ortalamaya dönüş teoriye geliyor (0.59 → 0.35; mean ablation ile 0.44) ve oynaklığa tepki artıyor (3.36 → 4.39). Bu, iki hatanın ortak bir bileşeni olabilir. Etkinin geri kalanı birçok head'e dağılmış.
- **Deneme 13 (attention pattern):** k0h2 son değere değil, yakın komşularına bakıyor (ort. uzaklık 8, düzgün dağılımda 67): yerel bir smoothing head'i. 16 head'de, ne kadar yerel bakıyorsa kapatılınca ortalamaya dönüş o kadar hızlanıyor (Spearman 0.68–0.74, p < 0.005). Hipotez: yerel head'ler tahmini kalıcılığa (random walk), global head'ler ortalamaya çekiyor.
- **Deneme 14 (gerçek veri):** SPY, AAPL, BIST 100, EUR/USD, VIX'te k0h2 kapatılınca %10–90 aralığının kapsaması %70–74'ten %41–61'e düşüyor (model aşırı emin); kontrol head kapsamaya etkisiz. Sentetikte hataya katkı yapan head, gerçek veride **risk kalibrasyonu için gerekli.** VIX'te kapatmak tahmini iyileştirmiyor.
- **Deneme 15 (activation patching + hafıza taraması):** Son K değer ortak, geçmiş farklı serilerle: model ortalamaya dönüşe büyük ölçüde **son ~10–20 değere** bakarak karar veriyor (K = 20'de geçmişin etkisi 0.88 → 0.07). Bu kısa etkin hafıza, ρ = 0.9'daki hatayı açıklıyor. Patching'de bilgi dağınık: hiçbir head %12'den fazlasını taşımıyor; uzağa bakan head'lerin ortalamayı taşıdığı hipotezi desteklenmedi. İlk tasarımdaki hatayı kontrol yakaladı.
- **Deneme 15 (devam, dört model):** Etkin hafıza model boyutuyla **değişmiyor**: tiny, small, base ve large (8M → 710M) dördü de son ~10–20 değere bakıyor. Patching'de small ve base'de bilgi tüm head'lere dağınık (tümü birlikte 0.73 / 0.88, kontrol ≈ 0; hiçbir head ya da katman tek başına anlamlı değil). large'da etkinin %96'sı **katman 0'da** toplanıyor, ama o katmanın 16 head'inin hiçbiri tek başına bir şey yapmıyor.
- **Deneme 16 (gerçek veri, dört model):** Gerçek fiyatlarda 100 günden eski geçmiş doğruluğa katkı vermiyor; 20 güne inince hata %10–20 artıyor. Büyük modeller kısa geçmişe daha az duyarlı, yani daha uzun hafıza kullanmıyorlar. VIX'te 200 günlük ortalamaya dönüş, geçmiş kısalınca artıyor: model uzun dönem seviyesini kullanmıyor.
- Sıradaki soru: large'da katman 0'ın iç yapısı; decoder cross-attention; trend için causal test.
