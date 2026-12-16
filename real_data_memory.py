"""
Deney 16: Gerçek veride hafıza – model gerçek fiyat serilerinde de sadece son ~20 güne mi bakıyor?

Deneme 15 (sentetik veri): dört Chronos modelinde de (tiny, small, base, large) etkin hafıza ~10–20 adım;
model büyüdükçe uzamıyor. Burada aynı soruyu gerçek veride soruyoruz.

Veri: Deneme 14'teki günlük kapanışlar (data/*.csv, Yahoo Finance; 2012–2025):
  SPY, AAPL, XU100.IS (BIST 100), EURUSD=X : random walk'a yakın fiyatlar
  ^VIX : bilinen ortalamaya dönen seri (uzun geçmişi kullanmak burada işe yarar)
Pencereler: Deneme 14 ile aynı (seed 0, seri başına 60 pencere; 200 gün geçmiş, 10 gün tahmin).

Yöntem: aynı pencereyi modele farklı uzunlukta geçmişle veriyoruz: son K gün, K = 200 (tam), 100, 40, 20, 10.
Ölçüler (h = 10. gün, medyan tahmin):
  1) Tahmin farkı D_K = |medyan_K − medyan_200| / (σ_gün · √10)
       σ_gün: pencerenin günlük değişimlerinin std'si. D, farkı "10 günlük tipik oynama" cinsinden verir.
       Gürültü tabanı: K = 200'ü farklı örnekleme seed'iyle tekrar çalıştırmak (aynı girdi, sadece rastgelelik).
       D_K gürültü tabanına inmişse, K'dan eski geçmiş tahmini değiştirmiyor demektir.
  2) Uzun ortalamaya dönüş β_K = Σ (medyan_K − son) · (ort_200 − son) / Σ (ort_200 − son)²
       ort_200: 200 günlük pencerenin ortalaması (K ne olursa olsun aynı). Model uzun dönem ortalamasını
       kullanıyorsa β > 0. K küçülünce β düşüyorsa, model o ortalamayı ancak geçmiş uzunken "görüyor".
  3) Göreli hata = MAE(medyan, gerçek) / MAE(naive, gerçek); naive = son değeri tekrar et. < 1: naive'den iyi.

Çalıştırma:
  PyCharm (sağ tık -> Run): tiny, Mac CPU'da birkaç dakika.
  Komut satırı / Colab:     python real_data_memory.py small   (ya da base, large)
"""

import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

CONFIG = {
    "device": "auto",       # "auto": GPU (cuda) varsa onu, yoksa CPU
    "tickers": ["SPY", "AAPL", "XU100.IS", "EURUSD=X", "^VIX"],
    "context_length": 200,
    "contexts": [200, 100, 40, 20, 10],
    "horizon": 10,
    "n_windows": 60,
    "n_reference": 60,      # Deneme 14 ile aynı pencereleri almak için (orada mean ablation referansıydı)
    "num_samples": 50,
    "predict_batch": 20,
    "seed": 0,
    "noise_seed": 1,        # gürültü tabanı: K = 200, farklı örnekleme seed'i
}

RUN = sys.argv[1] if len(sys.argv) > 1 else "tiny"
PRESETS = {
    "tiny":  {"model": "amazon/chronos-t5-tiny",  "exp_name": "exp16_real_data_memory"},
    "small": {"model": "amazon/chronos-t5-small", "exp_name": "exp16_real_data_memory_small", "predict_batch": 4},
    "base":  {"model": "amazon/chronos-t5-base",  "exp_name": "exp16_real_data_memory_base",  "predict_batch": 2},
    "large": {"model": "amazon/chronos-t5-large", "exp_name": "exp16_real_data_memory_large", "predict_batch": 2},
}
if RUN not in PRESETS:
    sys.exit(f"Bilinmeyen model '{RUN}'. Seçenekler: {', '.join(PRESETS)}")
CONFIG.update(PRESETS[RUN])

NAMES = {"SPY": "SPY", "AAPL": "AAPL", "XU100.IS": "BIST 100", "EURUSD=X": "EUR/USD", "^VIX": "VIX"}


def load_close(ticker):
    """data/<ticker>.csv'den okur (Deneme 14'ün indirdiği veri; tekrarlanabilirlik için yeniden indirmez)."""
    path = os.path.join("data", f"{ticker}.csv")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return np.array([float(r["Close"]) for r in rows if r["Close"] not in ("", "null")])


def windows(close, cfg, rng, n):
    """Deneme 14'teki (real_data.py) ile aynı pencere seçimi."""
    L, H = cfg["context_length"], cfg["horizon"]
    starts = rng.choice(len(close) - L - H, size=n, replace=False)
    ctx = np.stack([close[s:s + L] for s in starts])
    fut = np.stack([close[s + L:s + L + H] for s in starts])
    return ctx, fut


@torch.no_grad()
def median_forecast(pipe, ctx, cfg, seed):
    torch.manual_seed(seed)                     # her K'da aynı örnekleme -> eşleştirilmiş karşılaştırma
    pb, out = cfg["predict_batch"], []
    for i in range(0, len(ctx), pb):
        s = pipe.predict(torch.tensor(ctx[i:i + pb], dtype=torch.float32),
                         prediction_length=cfg["horizon"], num_samples=cfg["num_samples"]).numpy()
        out.append(np.median(s, axis=1))
    return np.concatenate(out)                  # (n, H)


def main():
    cfg = CONFIG
    if cfg["device"] == "auto":
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(cfg["model"], device_map=cfg["device"], dtype=torch.float32)
    print(f"== {cfg['exp_name']} | {cfg['model']} | cihaz: {cfg['device']} | geçmiş K = {cfg['contexts']}", flush=True)

    rng = np.random.default_rng(cfg["seed"])
    H, Ks = cfg["horizon"], cfg["contexts"]
    results = {}
    for tk in cfg["tickers"]:
        close = load_close(tk)
        ctx, fut = windows(close, cfg, rng, cfg["n_windows"])
        windows(close, cfg, rng, cfg["n_reference"])          # Deneme 14 ile aynı rng sırası
        last = ctx[:, -1]
        sig = np.diff(ctx, axis=1).std(1) * np.sqrt(H)          # 10 günlük tipik oynama
        lr_mean = ctx.mean(1) - last                            # uzun (200 gün) ortalamaya uzaklık
        naive_mae = np.abs(fut - last[:, None]).mean()

        full = median_forecast(pipe, ctx, cfg, cfg["seed"])
        noise = median_forecast(pipe, ctx, cfg, cfg["noise_seed"])
        res = {"noise_D": float(np.mean(np.abs(noise[:, -1] - full[:, -1]) / sig)), "K": {}}
        for K in Ks:
            med = full if K == cfg["context_length"] else median_forecast(pipe, ctx[:, -K:], cfg, cfg["seed"])
            D = float(np.mean(np.abs(med[:, -1] - full[:, -1]) / sig))
            beta = float(((med[:, -1] - last) * lr_mean).sum() / (lr_mean ** 2).sum())
            rel = float(np.abs(fut - med).mean() / naive_mae)
            res["K"][K] = {"D": D, "beta": beta, "rel_error": rel}
        results[tk] = res
        print(f"\n{NAMES[tk]:<9} gürültü tabanı D = {res['noise_D']:.3f}   (geçen süre {(time.time() - t0) / 60:.1f} dk)")
        print("   K:            " + "".join(f"{K:>8}" for K in Ks))
        for key, lab in [("D", "tahmin farkı D"), ("beta", "uzun ort. β"), ("rel_error", "göreli hata")]:
            print(f"   {lab:<14}" + "".join(f"{res['K'][K][key]:8.3f}" for K in Ks), flush=True)

    # özet: K'nın kaç olduğunda tahmin tam geçmişle aynı (gürültü tabanının 2 katı içinde) kalıyor?
    print(f"\n== Özet ({cfg['model']}) | toplam süre {(time.time() - t0) / 60:.1f} dk")
    for tk in cfg["tickers"]:
        r = results[tk]
        kmin = Ks[0]
        for K in sorted(Ks, reverse=True):          # uzundan kısaya: ilk kez gürültüyü aştığı yerde dur
            if r["K"][K]["D"] > 2 * r["noise_D"]:
                break
            kmin = K
        print(f"  {NAMES[tk]:<9} tahmin tam geçmişle aynı kalan en kısa K: {kmin} gün"
              f" | β: tam {r['K'][Ks[0]]['beta']:+.3f} -> K = 20: {r['K'][20]['beta']:+.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    colors = ["#1b2a4a", "#5b95cf", "#9aa0a8", "#6b8e5a", "#e08a2c"]   # VIX (son) vurgulu
    for (tk, col) in zip(cfg["tickers"], colors):
        r = results[tk]
        for a, key in zip(ax, ["D", "beta", "rel_error"]):
            a.plot(Ks, [r["K"][K][key] for K in Ks], marker="o", lw=2, ms=6, color=col, label=NAMES[tk])
        ax[0].axhline(2 * r["noise_D"], color=col, lw=0.8, ls=":")
    ax[0].set_title("Tahmin farkı (tam geçmişe göre)\nnoktalı: gürültü tabanının 2 katı", fontsize=10)
    ax[0].set_ylabel("|medyan_K − medyan_200| / (σ_gün·√10)")
    ax[1].set_title("Uzun dönem (200 gün) ortalamasına dönüş β", fontsize=10)
    ax[1].axhline(0, color="black", lw=0.8)
    ax[2].set_title("Göreli hata (MAE / naive MAE; < 1 daha iyi)", fontsize=10)
    ax[2].axhline(1, color="black", lw=0.8, ls="--")
    for a in ax:
        a.set_xscale("log")
        a.set_xticks(Ks)
        a.set_xticklabels(Ks)
        a.minorticks_off()
        a.set_xlabel("modele verilen geçmiş K (gün)")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{cfg['exp_name']} | {cfg['model']} | gerçek veri, {cfg['n_windows']} pencere/seri, "
                 f"h = {H} gün", fontsize=10)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig(f"results/figures/{cfg['exp_name']}.png", dpi=150)
    with open(f"results/{cfg['exp_name']}.json", "w") as f:
        json.dump({"config": cfg, "results": results, "minutes": (time.time() - t0) / 60}, f, indent=2)
    print(f"\nKaydedildi: results/figures/{cfg['exp_name']}.png ve results/{cfg['exp_name']}.json")


if __name__ == "__main__":
    main()
