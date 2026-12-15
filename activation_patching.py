"""
Deney 15: Activation patching ve hafıza taraması – ortalamaya dönüş bilgisi nereden geliyor?

Deneme 12–13'ün hipotezi: yerel head'ler (k0h2 gibi, ~8 adım öteye bakan) "seri şu an nerede"
bilgisini öne çıkarıp tahmini kalıcılığa (random walk'a) çekiyor; uzun dönem ortalamayı ise
uzağa bakan head'ler görüyor. Ablation "bu head gerekli mi?" diye soruyordu; patching
"bilgi hangi head'den akıyor?" diye soruyor.

Veri (minimal üçlü): standardize uzayda üç seri, SON K DEĞERİ BİREBİR AYNI, sadece geçmişleri farklı:
    temiz (clean)  : geçmişi AR(1), ρ = 0.5   -> model ortalamaya döner
    bozuk (corrupt): geçmişi random walk      -> model kalıcı tahmin yapar
    kontrol        : geçmişi BAŞKA bir random walk
  Geçmiş, Chronos'un ölçekleme sabiti (ortalama mutlak değer) üç seride aynı olacak şekilde ölçeklenir;
  böylece son K değer üç seride de aynı token'lara düşer (script bunu kontrol edip yazdırır).

1) Hafıza taraması: K = 0, 5, 10, 20, 40, 80 iken temiz ve bozuk serinin slope'u.
   K büyüdükçe iki slope'un ne kadar hızlı birleştiği, modelin geçmişin ne kadarını kullandığını gösterir.

2) Activation patching (K = CONFIG["tail"], varsayılan 5):
  - Bozuk serinin tahmininde tek bir head'in çıktısını temiz serideki çıktısıyla değiştir
    (SelfAttention.o'ya giren vektörün o head'e ait dilimi).
  - Geri kazanım r = (slope_bozuk − slope_yamalı) / (slope_bozuk − slope_temiz)
      r ≈ 0: bu head'in temiz çıktısı tahmini değiştirmiyor; r ≈ 1: tek başına geri getiriyor.
  - Kontrol: aynı head'i kontrol serisinden yamalamak. Doğru tasarımda r_kontrol ≈ 0 olmalı.
  - Ayrıca katman katman ve tüm head'ler birlikte yamalanır (kontrolüyle birlikte okunmalı).
  - Son olarak her head'in attention uzaklığı (Deneme 13) ile r arasındaki Spearman korelasyonu.

Ölçü: bağlam ortalamasına dönüş eğimi (standardize uzayda), h = 10:
      slope = Σ medyan_h · z_T / Σ z_T²   (0 = ortalamaya döner, 1 = kalıcı)

Sürüm geçmişi (sonuç dosyaları results/ altında):
  v1 (exp15_activation_patching): son değerler ortak değildi. 16 head'in kontrolü r = 0.98 çıktı
     -> etki ortalamaya dönüşten değil, seviye bilgisinin bozulmasından geliyordu. Tasarım hatası.
  v2 (exp15b_activation_patching): son K = 20 değer ortak. Temiz 0.83, bozuk 0.91: fark küçük,
     r gürültülü. Ama bu, modelin son ~20 değere bakarak karar verdiğini gösterdi.
  v3 (exp15c_activation_patching, bu sürüm): hafıza taraması + K = 5 ile patching.
  v2'yi tekrar üretmek için: CONFIG["tail"] = 20.

Fonksiyonlar attn_pattern.py'den alınır (aynı klasörde olmalı).
Çalıştırma: aşağıda RUN = "tiny" | "small" | "base" seç, sağ tık -> Run.
Süre: tiny ~30 dk, small ~3–5 saat, base ~8–12 saat (kaba tahmin).
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

import attn_pattern

CONFIG = {
    "device": "cpu",
    "mu": 100.0,
    "sigma": 1.0,
    "rho_clean": 0.5,
    "tail": 5,                  # patching'de üç seride ortak olan son değer sayısı
    "tail_sweep": [0, 5, 10, 20, 40, 80],   # hafıza taraması: ortak son kısmın uzunlukları
    "context_length": 200,
    "horizon": 10,
    "num_samples": 50,
    "n_test": 100,
    "predict_batch": 20,
    "seeds": [0, 1, 2],
    "per_head_control": True,   # base/large için False: head başına kontrolü atla (süre ~yarıya iner)
    "last_k": 5,          # attention ölçüleri için (attn_pattern.py ile aynı)
    "same_bin": 2,
}

# Hangi modelde çalışacağını buradan seç: "tiny", "small" ya da "base".
# Her modelin ayarları aşağıda; sonuçlar kendi adıyla kaydedilir, birbirinin üzerine yazmaz.
RUN = "tiny"

PRESETS = {
    # 8M parametre, 4 katman × 4 head. ~30 dk.
    "tiny":  {"model": "amazon/chronos-t5-tiny",  "exp_name": "exp15c_activation_patching",
              "seeds": [0, 1, 2], "per_head_control": True},
    # 46M parametre, 6 katman × 8 head. ~3–5 saat (bir gece).
    "small": {"model": "amazon/chronos-t5-small", "exp_name": "exp15c_activation_patching_small",
              "seeds": [0, 1, 2], "per_head_control": True},
    # 200M parametre, 12 katman × 12 head. Head başına kontrol kapalı, 1 seed. ~8–12 saat.
    "base":  {"model": "amazon/chronos-t5-base",  "exp_name": "exp15c_activation_patching_base",
              "seeds": [0], "per_head_control": False},
}
CONFIG.update(PRESETS[RUN])


def _ar1(n, length, rho, rng):
    x = np.empty((n, length))
    eps = rng.standard_normal((n, length))
    x[:, 0] = eps[:, 0] / np.sqrt(1 - rho**2)
    for t in range(1, length):
        x[:, t] = rho * x[:, t - 1] + eps[:, t]
    return x


def _rw(n, length, rng):
    return np.cumsum(rng.standard_normal((n, length)), axis=1)


def _z(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)


def make_triplet(n, length, tail, rho, rng):
    """Standardize uzayda üç seri: son 'tail' değeri ortak, geçmişler farklı.
    Döndürür: z_temiz, z_bozuk, z_kontrol (n, length) ve geçmiş ölçek katsayıları."""
    zr = _z(_rw(n, length, rng))                         # bozuk: kendi doğal random walk'u
    tl = zr[:, -tail:]
    target = np.abs(zr).mean(1)                          # Chronos'un ölçekleme sabiti (ortalama |x|)

    def splice(hist):
        # geçmişi a katsayısıyla ölçekle ki tüm serinin ortalama |x|'i bozukla aynı olsun
        a = (length * target - np.abs(tl).sum(1)) / np.abs(hist).sum(1)
        a = np.clip(a, 0.2, 5.0)
        return np.concatenate([hist * a[:, None], tl], axis=1), a

    zc, ac = splice(_z(_ar1(n, length - tail, rho, rng)))
    zk, ak = splice(_z(_rw(n, length - tail, rng)))
    return zc, zr, zk, ac, ak


class HeadPatcher:
    """Encoder self-attention'ın çıkış projeksiyonuna (o) giren vektörde seçili head dilimlerini
    başka bir girdiden kaydedilmiş değerlerle değiştirir."""

    def __init__(self, encoder):
        self.blocks = [blk.layer[0].SelfAttention for blk in encoder.block]
        self.n_layers = len(self.blocks)
        self.n_heads = self.blocks[0].n_heads
        self.d_kv = self.blocks[0].key_value_proj_dim
        self.capture = None       # kayıt modu: [layer] -> list of tensors
        self.source = None        # [layer] -> tensor (N, T, n_heads*d_kv)
        self.targets = set()      # {(layer, head)}
        self.rows = None          # source içindeki o anki alt-batch
        for li, att in enumerate(self.blocks):
            att.o.register_forward_pre_hook(self._make_hook(li))

    def _make_hook(self, li):
        def hook(module, args):
            x = args[0]
            if self.capture is not None:
                self.capture[li].append(x.detach().clone())
                return None
            heads = [h for (l, h) in self.targets if l == li]
            if not heads:
                return None
            src = self.source[li][self.rows]
            if src.shape[0] != x.shape[0]:          # bazı sürümler encoder'ı örnek sayısı kadar çoğaltır
                src = src.repeat_interleave(x.shape[0] // src.shape[0], 0)
            assert src.shape == x.shape, f"şekil uyuşmuyor: kaynak {tuple(src.shape)}, hedef {tuple(x.shape)}"
            x = x.clone()
            for h in heads:
                sl = slice(h * self.d_kv, (h + 1) * self.d_kv)
                x[..., sl] = src[..., sl]
            return (x,)
        return hook

    @torch.no_grad()
    def record(self, pipe, z, batch_size):
        """z serileri için her katmandaki head çıktılarını kaydet."""
        self.capture = [[] for _ in range(self.n_layers)]
        for i in range(0, len(z), batch_size):
            ctx = pipe._prepare_and_validate_context(context=torch.tensor(z[i:i + batch_size], dtype=torch.float32))
            ids, mask, _ = pipe.tokenizer.context_input_transform(ctx)
            pipe.model.model.encoder(input_ids=ids, attention_mask=mask, return_dict=True)
        out = [torch.cat(c, 0) for c in self.capture]
        self.capture = None
        return out


def slope_to_context_mean(pipe, z, cfg, seed, patcher=None):
    """Standardize seride (bağlam ortalaması 0) h = horizon'daki dönüş eğimi."""
    torch.manual_seed(seed)                       # her koşulda aynı örnekleme -> eşleştirilmiş karşılaştırma
    pb = cfg["predict_batch"]
    med = []
    for i in range(0, len(z), pb):
        if patcher is not None:
            patcher.rows = slice(i, i + pb)
        s = pipe.predict(torch.tensor(z[i:i + pb], dtype=torch.float32),
                         prediction_length=cfg["horizon"], num_samples=cfg["num_samples"]).numpy()
        med.append(np.median(s, axis=1)[:, -1])
    med = np.concatenate(med)
    d0 = z[:, -1]
    return float((med * d0).sum() / (d0**2).sum())


def memory_sweep(pipe, cfg):
    """Hafıza taraması: son K değer ortak, geçmiş AR(1) (temiz) ya da random walk (bozuk).
    K büyüdükçe temiz serinin slope'u bozuğunkine yaklaşır; ne kadar hızlı yaklaştığı,
    modelin geçmişin ne kadarını kullandığını gösterir."""
    n, Lc = cfg["n_test"], cfg["context_length"]
    out = {"tail": cfg["tail_sweep"], "clean": [], "corrupt": []}
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(1000 + seed)
        cl, co = [], []
        for K in cfg["tail_sweep"]:
            if K == 0:
                zc, zr = _z(_ar1(n, Lc, cfg["rho_clean"], rng)), _z(_rw(n, Lc, rng))
            else:
                zc, zr, _, _, _ = make_triplet(n, Lc, K, cfg["rho_clean"], rng)
            cl.append(slope_to_context_mean(pipe, zc, cfg, seed))
            co.append(slope_to_context_mean(pipe, zr, cfg, seed))
        out["clean"].append(cl)
        out["corrupt"].append(co)
        print(f"   hafıza taraması seed {seed}: " + "  ".join(f"K={K}: {c:.2f}" for K, c in zip(cfg["tail_sweep"], cl)), flush=True)
    c, r = np.mean(out["clean"], 0), np.mean(out["corrupt"], 0)
    print("\n== Hafıza taraması (son K değer ortak; geçmiş AR(1) ρ = %.1f vs random walk)" % cfg["rho_clean"])
    print("   K (ortak son değer):   " + "".join(f"{K:>7}" for K in cfg["tail_sweep"]))
    print("   temiz geçmiş slope:    " + "".join(f"{v:7.2f}" for v in c))
    print("   random walk slope:     " + "".join(f"{v:7.2f}" for v in r))
    print("   geçmişin etkisi (fark):" + "".join(f"{v:7.2f}" for v in r - c), flush=True)
    return out


def token_tail_match(pipe, za, zb, tail):
    """İki serinin son 'tail' değerinin Chronos token'larının aynı olma oranı."""
    def toks(z):
        ctx = pipe._prepare_and_validate_context(context=torch.tensor(z, dtype=torch.float32))
        ids, mask, _ = pipe.tokenizer.context_input_transform(ctx)
        return ids.numpy()
    a, b = toks(za), toks(zb)
    return float((a[:, -tail - 1:] == b[:, -tail - 1:]).mean())


def attention_distance(pipe, z, cfg):
    """Deneme 13'teki ağırlıklı attention uzaklığı, her head için (L, H)."""
    m = pipe.model.model
    if hasattr(m, "set_attn_implementation"):
        m.set_attn_implementation("eager")
    else:
        m.config._attn_implementation = "eager"
    attn_pattern._EOS["id"] = pipe.tokenizer.config.eos_token_id
    with torch.no_grad():
        att, ids, mask = attn_pattern.get_attentions(pipe, z)
    res = attn_pattern.head_metrics(att, ids, mask, cfg)
    return res["dist"]          # head_metrics zaten seri sayısına bölüyor


def main():
    cfg = CONFIG
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(cfg["model"], device_map=cfg["device"], dtype=torch.float32)
    pat = HeadPatcher(pipe.model.model.encoder)
    L, H = pat.n_layers, pat.n_heads
    n, Lc = cfg["n_test"], cfg["context_length"]
    print(f"== {cfg['exp_name']} | {cfg['model']} | {L} katman × {H} head", flush=True)

    print("\nHafıza taraması (~3–5 dk) ...", flush=True)
    sweep = memory_sweep(pipe, cfg)
    print(f"\nPatching: ortak son {cfg['tail']} değer", flush=True)

    res = {"clean": [], "corrupt": [], "head": [], "control": [], "layer": [], "all": [], "all_control": []}
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        zc, zr, zr2, ac, ak = make_triplet(n, Lc, cfg["tail"], cfg["rho_clean"], rng)
        clip = np.mean((ac <= 0.2) | (ac >= 5.0) | (ak <= 0.2) | (ak >= 5.0))
        src_clean = pat.record(pipe, zc, cfg["predict_batch"])
        src_ctrl = pat.record(pipe, zr2, cfg["predict_batch"])
        tok_same = token_tail_match(pipe, zc, zr, cfg["tail"]), token_tail_match(pipe, zr2, zr, cfg["tail"])

        s_clean = slope_to_context_mean(pipe, zc, cfg, seed)
        s_corr = slope_to_context_mean(pipe, zr, cfg, seed)
        gap = s_corr - s_clean
        print(f"\nseed {seed} | temiz (ρ = {cfg['rho_clean']}) slope {s_clean:.3f} | bozuk (random walk) slope {s_corr:.3f}"
              f" | son {cfg['tail']} token aynı: temiz %{100 * tok_same[0]:.0f}, kontrol %{100 * tok_same[1]:.0f}"
              f" | ölçek kırpılan seri %{100 * clip:.0f}", flush=True)
        if gap < 0.2:
            print("   UYARI: temiz ile bozuk arasındaki fark küçük; r değerleri gürültülü olabilir.", flush=True)

        def run(targets, source):
            pat.targets, pat.source = set(targets), source
            s = slope_to_context_mean(pipe, zr, cfg, seed, pat)
            pat.targets = set()
            return (s_corr - s) / gap

        head = np.zeros((L, H))
        ctrl = np.zeros((L, H))
        for li in range(L):
            for h in range(H):
                head[li, h] = run([(li, h)], src_clean)
                ctrl[li, h] = run([(li, h)], src_ctrl) if cfg["per_head_control"] else np.nan
            print(f"   katman {li}: r = " + "  ".join(f"h{h} {head[li, h]:+.2f}" for h in range(H))
                  + ("   | kontrol: " + "  ".join(f"{ctrl[li, h]:+.2f}" for h in range(H)) if cfg["per_head_control"] else ""),
                  flush=True)
        layer = [run([(li, h) for h in range(H)], src_clean) for li in range(L)]
        allh = run([(li, h) for li in range(L) for h in range(H)], src_clean)
        allc = run([(li, h) for li in range(L) for h in range(H)], src_ctrl)
        print("   katman katman (4 head birlikte): " + "  ".join(f"k{li} {r:+.2f}" for li, r in enumerate(layer)))
        print(f"   16 head birlikte: r = {allh:+.2f} | kontrol (başka random walk'tan): {allc:+.2f}", flush=True)
        for k, v in [("clean", s_clean), ("corrupt", s_corr), ("head", head.tolist()), ("control", ctrl.tolist()),
                     ("layer", layer), ("all", allh), ("all_control", allc)]:
            res[k].append(v)

    # attention uzaklığı (Deneme 13'teki ölçü), temiz ve bozuk seriler birlikte
    rng = np.random.default_rng(99)
    c, r, _, _, _ = make_triplet(n, Lc, cfg["tail"], cfg["rho_clean"], rng)
    dist = attention_distance(pipe, np.concatenate([c, r]), cfg)

    head = np.array(res["head"])          # (seeds, L, H)
    ctrl = np.array(res["control"])
    hm, hs = head.mean(0), head.std(0)
    cm, cs = ctrl.mean(0), ctrl.std(0)
    if cfg["per_head_control"]:
        noise = np.abs(ctrl).mean() + 2 * ctrl.std()
    else:   # head başına kontrol yoksa: 16 head birlikte kontrolün büyüklüğü
        noise = float(np.abs(res["all_control"]).mean())
    rho_s, p_s = spearmanr(dist.ravel(), hm.ravel())

    print(f"\n== Sonuç ({len(cfg['seeds'])} seed ortalaması)")
    print(f"Temiz slope {np.mean(res['clean']):.3f}, bozuk slope {np.mean(res['corrupt']):.3f}")
    print("Geri kazanım r (head başına, ortalama ± std):")
    print("          " + "".join(f"head {h:<13}" for h in range(H)))
    for li in range(L):
        print(f"  katman {li} " + "".join(f"{hm[li, h]:+.2f} ±{hs[li, h]:.2f}     " for h in range(H)))
    if cfg["per_head_control"]:
        print(f"Kontrol (başka random walk'tan yama): ortalama |r| = {np.abs(cm).mean():.3f}; gürültü eşiği ≈ {noise:.3f}")
    else:
        print(f"Head başına kontrol kapalı; gürültü eşiği = 16 head birlikte kontrolün |r|'si ≈ {noise:.3f}")
    if len(cfg["seeds"]) == 1:
        print("Not: tek seed -> std hesaplanamıyor; 'güvenilir' listesi sadece gürültü eşiğine göre.")
    print("Katman katman: " + "  ".join(f"k{li} {m:+.2f}" for li, m in enumerate(np.mean(res['layer'], 0))))
    print(f"16 head birlikte: {np.mean(res['all']):+.2f} | kontrol: {np.mean(res['all_control']):+.2f}")
    li, h = np.unravel_index(hm.argmax(), (L, H))
    print(f"En büyük geri kazanım: katman {li}, head {h}: r = {hm[li, h]:+.2f} (attention uzaklığı {dist[li, h]:.1f})")
    print(f"k0h2: r = {hm[0, 2]:+.2f} ±{hs[0, 2]:.2f} (attention uzaklığı {dist[0, 2]:.1f})")
    hits = [f"k{a}h{b} ({hm[a, b]:+.2f})" for a, b in zip(*np.where((hm > noise) & (hm > 2 * hs)))]
    print("Güvenilir geri kazanım (r > gürültü eşiği ve > 2 std): " + (", ".join(hits) if hits else "yok"))
    gap_m = np.mean(np.array(res["corrupt"]) - np.array(res["clean"]))
    print(f"Temiz–bozuk farkı (r'nin paydası): {gap_m:.3f}" + ("  <- küçük: r gürültülü" if gap_m < 0.2 else ""))
    print("Not: 16 head birlikte yamalamak modeli alışık olmadığı bir duruma sokabilir; kontrolüyle birlikte okunmalı.")
    print(f"Attention uzaklığı – geri kazanım Spearman: {rho_s:+.2f} (p = {p_s:.3f})")
    print("  (+ : uzağa bakan head'ler ortalamaya dönüş bilgisini daha çok taşıyor -> hipotezle uyumlu)")

    fig, ax = plt.subplots(1, 4, figsize=(21, 4.6), gridspec_kw={"width_ratios": [1.1, 1, 1.1, 1]})
    lim = max(np.abs(hm).max(), 1e-6)
    im = ax[0].imshow(hm, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for a in range(L):
        for b in range(H):
            ax[0].text(b, a, f"{hm[a, b]:+.2f}\n±{hs[a, b]:.2f}", ha="center", va="center", fontsize=8,
                       color="white" if abs(hm[a, b]) > 0.6 * lim else "black")
    ax[0].set_xticks(range(H)); ax[0].set_yticks(range(L))
    ax[0].set_xlabel("head"); ax[0].set_ylabel("encoder katmanı")
    ax[0].set_title("Geri kazanım r (tek head yamalanınca)\n1 = ortalamaya dönüş tamamen geri geliyor", fontsize=9)
    fig.colorbar(im, ax=ax[0], shrink=0.8)

    labels = [f"katman {li}" for li in range(L)] + ["16 head", "16 head\nkontrol"]
    vals = list(np.mean(res["layer"], 0)) + [np.mean(res["all"]), np.mean(res["all_control"])]
    errs = list(np.std(res["layer"], 0)) + [np.std(res["all"]), np.std(res["all_control"])]
    ax[1].bar(range(len(vals)), vals, yerr=errs, color=["#1b2a4a"] * L + ["#e08a2c", "#9aa0a8"], capsize=3)
    ax[1].axhline(0, color="black", lw=0.8)
    ax[1].set_xticks(range(len(vals))); ax[1].set_xticklabels(labels, fontsize=8)
    ax[1].set_ylabel("geri kazanım r")
    ax[1].set_title("Birlikte yamalama", fontsize=9)
    ax[1].spines[["top", "right"]].set_visible(False)

    ax[2].scatter(dist.ravel(), hm.ravel(), color="#1b2a4a", label="temizden yama")
    if cfg["per_head_control"]:
        ax[2].scatter(dist.ravel(), cm.ravel(), color="#9aa0a8", marker="x", label="kontrol")
    for a in range(L):
        for b in range(H):
            ax[2].annotate(f"k{a}h{b}", (dist[a, b], hm[a, b]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax[2].axhline(0, color="black", lw=0.8)
    ax[2].set_xlabel("attention uzaklığı (adım; küçük = yerel)")
    ax[2].set_ylabel("geri kazanım r")
    ax[2].set_title(f"Yerellik vs geri kazanım · Spearman {rho_s:+.2f} (p = {p_s:.3f})", fontsize=9)
    ax[2].legend(frameon=False, fontsize=8)
    ax[2].spines[["top", "right"]].set_visible(False)
    ks = cfg["tail_sweep"]
    ax[3].errorbar(ks, np.mean(sweep["clean"], 0), yerr=np.std(sweep["clean"], 0), marker="o", color="#1b2a4a",
                   label="geçmiş: AR(1), ortalamaya döner", capsize=3)
    ax[3].errorbar(ks, np.mean(sweep["corrupt"], 0), yerr=np.std(sweep["corrupt"], 0), marker="s", color="#e08a2c",
                   label="geçmiş: random walk", capsize=3)
    ax[3].set_xlabel("ortak son değer sayısı K")
    ax[3].set_ylabel(f"slope (h = {cfg['horizon']}; 0 = ortalamaya döner, 1 = kalıcı)")
    ax[3].set_title("Hafıza taraması: model geçmişin ne kadarını kullanıyor?", fontsize=9)
    ax[3].legend(frameon=False, fontsize=8)
    ax[3].spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{cfg['exp_name']} | {cfg['model']} | son {cfg['tail']} değer ortak; geçmiş: AR(1) ρ = {cfg['rho_clean']} "
                 f"vs random walk | h = {cfg['horizon']}", fontsize=10)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig(f"results/figures/{cfg['exp_name']}.png", dpi=150)
    with open(f"results/{cfg['exp_name']}.json", "w") as f:
        json.dump({"config": cfg, "results": res, "memory_sweep": sweep, "attention_distance": dist.tolist(),
                   "spearman": [float(rho_s), float(p_s)], "noise": float(noise)}, f, indent=2)
    print(f"\nKaydedildi: results/figures/{cfg['exp_name']}.png")


if __name__ == "__main__":
    main()
