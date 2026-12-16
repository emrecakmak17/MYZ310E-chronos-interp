"""
Deneme 15 özeti: dört Chronos modelinin (tiny, small, base, large) karşılaştırması.

activation_patching.py'nin her model için yazdığı sonuç dosyalarını okur, yeni bir şey çalıştırmaz:
    results/exp15c_activation_patching.json         (tiny,  Mac CPU)
    results/exp15c_activation_patching_small.json   (small, Colab T4)
    results/exp15c_activation_patching_base.json    (base,  Colab L4)
    results/exp15c_activation_patching_large.json   (large, Colab A100)

Grafik:
  (a) Hafıza taraması: "geçmişin etkisi" = random walk slope − AR(1) slope, ortak son değer sayısı K'ya göre.
      Eğri ne kadar uzun süre sıfırdan büyük kalırsa model geçmişin o kadar uzun kısmını kullanıyor.
  (b) Activation patching: tüm encoder head'leri birlikte yamalanınca geri kazanım r, kontrolü ve
      en güçlü tek katmanın r'si.

Çalıştırma: sağ tık -> Run (saniyeler sürer).
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

MODELS = [  # (etiket, dosya eki, parametre sayısı)
    ("tiny", "", "8M"),
    ("small", "_small", "46M"),
    ("base", "_base", "200M"),
    ("large", "_large", "710M"),
]
# model boyutu sıralı bir büyüklük -> tek renk tonu, açıktan koyuya
COLORS = ["#9cc3e6", "#5b95cf", "#2c5f9e", "#1b2a4a"]
ACCENT, GRAY = "#e08a2c", "#9aa0a8"


def load(suffix):
    with open(f"results/exp15c_activation_patching{suffix}.json") as f:
        return json.load(f)


def main():
    rows = []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})

    for (name, suf, size), col in zip(MODELS, COLORS):
        d = load(suf)
        s, r = d["memory_sweep"], d["results"]
        ks = np.array(s["tail"])
        diff = np.array(s["corrupt"]) - np.array(s["clean"])          # (seeds, K)
        m, sd = diff.mean(0), diff.std(0)
        a1.errorbar(ks, m, yerr=sd, marker="o", ms=6, lw=2, capsize=3, color=col, label=f"{name} ({size})")

        lay = np.nanmean(r["layer"], 0)
        best = int(np.nanargmax(lay))
        lay_c = np.nanmean(r["layer_control"], 0)[best] if "layer_control" in r else np.nan
        rows.append(dict(name=name, size=size, mem=m, all=np.mean(r["all"]), all_sd=np.std(r["all"]),
                         all_c=np.mean(r["all_control"]), all_c_sd=np.std(r["all_control"]),
                         best=best, best_r=lay[best], best_c=lay_c, minutes=d.get("minutes"),
                         device=d["config"]["device"]))

    a1.axhline(0, color="black", lw=0.8)
    a1.set_xlabel("ortak son değer sayısı K (geçmişin bu kadarı iki seride aynı)")
    a1.set_ylabel("geçmişin etkisi\n(random walk slope − AR(1) slope, h = 10)")
    a1.set_title("(a) Hafıza: dört model de son ~10–20 değere bakıyor", fontsize=10)
    a1.legend(frameon=False, fontsize=8, title="model (parametre)", title_fontsize=8)
    a1.spines[["top", "right"]].set_visible(False)

    x = np.arange(len(rows))
    w = 0.26
    a2.bar(x - w, [q["all"] for q in rows], w, yerr=[q["all_sd"] for q in rows], capsize=2,
           color=COLORS, label="tüm head'ler birlikte (renk: model)")
    a2.bar(x, [q["all_c"] for q in rows], w, yerr=[q["all_c_sd"] for q in rows], capsize=2,
           color=GRAY, label="kontrol (başka random walk'tan)")
    a2.bar(x + w, [q["best_r"] for q in rows], w, color=ACCENT, label="en güçlü tek katman")
    for i, q in enumerate(rows):
        a2.annotate(f"k{q['best']}", (i + w, q["best_r"]), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8)
    a2.annotate("kontrol de yüksek:\nyorumlanamaz", (0 - w / 2, 1.0), xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=7, color="#555555")
    a2.axhline(0, color="black", lw=0.8)
    a2.set_xticks(x)
    a2.set_xticklabels([f"{q['name']}\n{q['size']}" for q in rows])
    a2.set_ylabel("geri kazanım r (1 = ortalamaya dönüş tamamen geri gelir)")
    a2.set_ylim(-0.1, 1.2)
    a2.set_title("(b) Patching: bilgi küçük modellerde dağınık, large'da katman 0'da", fontsize=10)
    a2.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    a2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Deneme 15 · Chronos model boyutu karşılaştırması · son 5 değer ortak; geçmiş AR(1) ρ = 0.5 vs random walk",
                 fontsize=10)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig("results/figures/exp15c_model_comparison.png", dpi=150)

    ks = load("")["memory_sweep"]["tail"]
    print("Geçmişin etkisi (random walk − AR(1) slope), K =", ks)
    for q in rows:
        print(f"  {q['name']:<6}" + "".join(f"{v:7.2f}" for v in q["mem"]))
    print("\nPatching (3 seed ortalaması):")
    print("  model   tümü    kontrol  en güçlü katman (r / kontrol)   süre, cihaz")
    for q in rows:
        bc = "—" if np.isnan(q["best_c"]) else f"{q['best_c']:+.2f}"
        dk = "—" if q["minutes"] is None else f"{q['minutes']:.0f}"
        print(f"  {q['name']:<6} {q['all']:+.2f}   {q['all_c']:+.2f}    k{q['best']:<2} {q['best_r']:+.2f} / {bc}"
              f"            {dk} dk, {q['device']}")
    print("\nKaydedildi: results/figures/exp15c_model_comparison.png")


if __name__ == "__main__":
    main()
