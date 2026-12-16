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
Çalıştırma:
  PyCharm (sağ tık -> Run): RUN = "tiny" çalışır (varsayılan, Mac CPU'da ~30 dk).
  Komut satırı / Colab:     python activation_patching.py small   (ya da base, large)
  Model adı komut satırından verilince dosyayı elle değiştirmeye gerek kalmaz.
  GPU varsa (Colab) otomatik kullanılır. small/base/large Colab GPU'sunda çalıştırıldı:
  8 GB RAM'li Mac'te small bile belleği doldurup takasa düşüyor.
Büyük modellerde (large) head head patching yapılmaz (384 head); sadece hafıza taraması ve
katman katman patching (her katmanın kontrolüyle) yapılır. Large'da etki katman 0'da toplandığı için
takip deneyi: python activation_patching.py large_k0 (sadece katman 0'ın 16 head'i, kontrolüyle).
"""

import json
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

import attn_pattern

CONFIG = {
    "device": "auto",     # "auto": GPU (cuda) varsa onu, yoksa CPU
    "mu": 100.0,
    "sigma": 1.0,
    "rho_clean": 0.5,
    "tail": 5,                  # patching'de üç seride ortak olan son değer sayısı
    "tail_sweep": [0, 5, 10, 20, 40, 80],   # hafıza taraması: ortak son kısmın uzunlukları
    "context_length": 200,
    "horizon": 10,
    "num_samples": 50,
    "n_test": 100,
    "predict_batch": 20,  # aynı anda işlenen seri sayısı; büyük modellerde bellek için küçültülür
    "seeds": [0, 1, 2],
    "per_head": True,           # False: head head patching atlanır, sadece katman katman (large için)
    "per_head_control": True,   # False: head başına kontrolü atla (süre ~yarıya iner)
    "layers": None,             # None: tüm katmanlar; liste (ör. [0]): head ve katman patching sadece bu katmanlarda
    "sweep": True,              # False: hafıza taraması atlanır (aynı model için zaten yapıldıysa)
    "last_k": 5,          # attention ölçüleri için (attn_pattern.py ile aynı)
    "same_bin": 2,
}

# Hangi modelde çalışacağı: "tiny", "small", "base" ya da "large".
# Varsayılan tiny; diğerleri komut satırından verilir: python activation_patching.py base
# Her modelin ayarları aşağıda; sonuçlar kendi adıyla kaydedilir, birbirinin üzerine yazmaz.
RUN = sys.argv[1] if len(sys.argv) > 1 else "tiny"

PRESETS = {
    # 8M parametre, 4 katman × 4 head. ~30 dk.
    "tiny":  {"model": "amazon/chronos-t5-tiny",  "exp_name": "exp15c_activation_patching",
              "seeds": [0, 1, 2], "per_head_control": True},
    # 46M parametre, 6 katman × 8 head.
    "small": {"model": "amazon/chronos-t5-small", "exp_name": "exp15c_activation_patching_small",
              "seeds": [0, 1, 2], "per_head_control": True, "predict_batch": 4},
    # 200M parametre, 12 katman × 12 head. Head başına kontrol kapalı (144 head; süre).
    "base":  {"model": "amazon/chronos-t5-base",  "exp_name": "exp15c_activation_patching_base",
              "seeds": [0, 1, 2], "per_head_control": False, "predict_batch": 2},
    # 710M parametre, 24 katman × 16 head. Sadece hafıza taraması + katman katman patching.
    "large": {"model": "amazon/chronos-t5-large", "exp_name": "exp15c_activation_patching_large",
              "seeds": [0, 1, 2], "per_head": False, "per_head_control": False, "predict_batch": 2},
    # large'ın takip deneyi: katman patching'de etkinin neredeyse tamamı katman 0'da çıktı (r = 0.96);
    # burada sadece katman 0'ın 16 head'i tek tek (kontrolüyle) yamalanır. Hafıza taraması tekrarlanmaz.
    "large_k0": {"model": "amazon/chronos-t5-large", "exp_name": "exp15c_activation_patching_large_k0",
                 "seeds": [0, 1, 2], "per_head": True, "per_head_control": True, "predict_batch": 2,
                 "layers": [0], "sweep": False},
}
if RUN not in PRESETS:
    sys.exit(f"Bilinmeyen model '{RUN}'. Seçenekler: {', '.join(PRESETS)}")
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
            dev = pipe.model.device
            pipe.model.model.encoder(input_ids=ids.to(dev), attention_mask=mask.to(dev), return_dict=True)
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
    dev, total, bs = pipe.model.device, 0.0, 20
    for i in range(0, len(z), bs):          # parça parça: attention matrisleri büyük modelde belleği doldurur
        ctx = pipe._prepare_and_validate_context(context=torch.tensor(z[i:i + bs], dtype=torch.float32))
        ids, mask, _ = pipe.tokenizer.context_input_transform(ctx)
        with torch.no_grad():
            out = m.encoder(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_attentions=True, return_dict=True)
        att = torch.stack(out.attentions, 1).float().cpu().numpy()      # (B, L, H, T, T)
        res = attn_pattern.head_metrics(att, ids.numpy(), mask.numpy(), cfg)
        total = total + res["dist"] * len(ids)                           # head_metrics seri sayısına bölüyor
    return total / len(z)


def main():
    cfg = CONFIG
    if cfg["device"] == "auto":
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(cfg["model"], device_map=cfg["device"], dtype=torch.float32)
    pat = HeadPatcher(pipe.model.model.encoder)
    L, H = pat.n_layers, pat.n_heads
    n, Lc = cfg["n_test"], cfg["context_length"]
    print(f"== {cfg['exp_name']} | {cfg['model']} | {L} katman × {H} head | cihaz: {cfg['device']}", flush=True)

    sweep = None
    if cfg["sweep"]:
        print("\nHafıza taraması ...", flush=True)
        sweep = memory_sweep(pipe, cfg)
        print(f"   (geçen süre {(time.time() - t0) / 60:.1f} dk)", flush=True)
    LS = list(range(L)) if cfg["layers"] is None else list(cfg["layers"])   # yamalanan katmanlar
    print(f"\nPatching: ortak son {cfg['tail']} değer", flush=True)

    res = {"clean": [], "corrupt": [], "head": [], "control": [], "layer": [], "layer_control": [],
           "all": [], "all_control": []}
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

        head = np.full((L, H), np.nan)
        ctrl = np.full((L, H), np.nan)
        for li in (LS if cfg["per_head"] else []):
            for h in range(H):
                head[li, h] = run([(li, h)], src_clean)
                ctrl[li, h] = run([(li, h)], src_ctrl) if cfg["per_head_control"] else np.nan
            print(f"   katman {li}: r = " + "  ".join(f"h{h} {head[li, h]:+.2f}" for h in range(H))
                  + ("   | kontrol: " + "  ".join(f"{ctrl[li, h]:+.2f}" for h in range(H)) if cfg["per_head_control"] else ""),
                  flush=True)
        layer = [run([(li, h) for h in range(H)], src_clean) if li in LS else np.nan for li in range(L)]
        layer_c = [run([(li, h) for h in range(H)], src_ctrl) if li in LS else np.nan for li in range(L)]
        allh = run([(li, h) for li in range(L) for h in range(H)], src_clean)
        allc = run([(li, h) for li in range(L) for h in range(H)], src_ctrl)
        print(f"   katman katman ({H} head birlikte): " + "  ".join(f"k{li} {layer[li]:+.2f}" for li in LS))
        print(f"   katman kontrol (başka random walk'tan):  " + "  ".join(f"k{li} {layer_c[li]:+.2f}" for li in LS))
        print(f"   {L * H} head birlikte: r = {allh:+.2f} | kontrol (başka random walk'tan): {allc:+.2f}"
              f" | geçen süre {(time.time() - t0) / 60:.1f} dk", flush=True)
        for k, v in [("clean", s_clean), ("corrupt", s_corr), ("head", head.tolist()), ("control", ctrl.tolist()),
                     ("layer", layer), ("layer_control", layer_c), ("all", allh), ("all_control", allc)]:
            res[k].append(v)

    # attention uzaklığı (Deneme 13'teki ölçü), temiz ve bozuk seriler birlikte; sadece head head analizde
    per_head = cfg["per_head"]
    if per_head:
        rng = np.random.default_rng(99)
        c, r, _, _, _ = make_triplet(n, Lc, cfg["tail"], cfg["rho_clean"], rng)
        dist = attention_distance(pipe, np.concatenate([c, r]), cfg)
    else:
        dist = np.full((L, H), np.nan)

    head = np.array(res["head"])          # (seeds, L, H); yamalanmayan katmanlar NaN
    ctrl = np.array(res["control"])
    hm, hs = head.mean(0), head.std(0)
    cm = ctrl.mean(0)
    lay, lay_s = np.mean(res["layer"], 0), np.std(res["layer"], 0)
    lay_c, lay_cs = np.mean(res["layer_control"], 0), np.std(res["layer_control"], 0)
    if per_head and cfg["per_head_control"]:
        noise = np.nanmean(np.abs(ctrl)) + 2 * np.nanstd(ctrl)
        noise_txt = f"head başına kontrol: ortalama |r| = {np.nanmean(np.abs(cm)):.3f}; gürültü eşiği ≈ {noise:.3f}"
    else:   # head başına kontrol yoksa: katman kontrollerinin büyüklüğü
        lc = np.array(res["layer_control"])
        noise = float(np.nanmean(np.abs(lc)) + 2 * np.nanstd(lc))
        noise_txt = f"head başına kontrol yok; gürültü eşiği = katman kontrollerinden ≈ {noise:.3f}"
    ok = np.isfinite(hm) & np.isfinite(dist)
    rho_s, p_s = spearmanr(dist[ok], hm[ok]) if per_head and ok.sum() > 2 else (np.nan, np.nan)
    gap_m = np.mean(np.array(res["corrupt"]) - np.array(res["clean"]))

    print(f"\n== Sonuç ({len(cfg['seeds'])} seed ortalaması) | toplam süre {(time.time() - t0) / 60:.1f} dk")
    print(f"Temiz slope {np.mean(res['clean']):.3f}, bozuk slope {np.mean(res['corrupt']):.3f}")
    print(f"Temiz–bozuk farkı (r'nin paydası): {gap_m:.3f}" + ("  <- küçük: r gürültülü" if gap_m < 0.2 else ""))
    print(noise_txt)
    if per_head:
        print("Geri kazanım r (head başına, ortalama ± std):")
        print("          " + "".join(f"head {h:<13}" for h in range(H)))
        for li in LS:
            print(f"  katman {li} " + "".join(f"{hm[li, h]:+.2f} ±{hs[li, h]:.2f}     " for h in range(H)))
        if cfg["per_head_control"]:
            print("Kontrol r (head başına, ortalama):")
            for li in LS:
                print(f"  katman {li} " + "".join(f"{cm[li, h]:+.2f}            " for h in range(H)))
        li, h = np.unravel_index(np.nanargmax(hm), (L, H))
        print(f"En büyük geri kazanım: katman {li}, head {h}: r = {hm[li, h]:+.2f} (attention uzaklığı {dist[li, h]:.1f})")
        if 0 in LS and H > 2:
            print(f"k0h2: r = {hm[0, 2]:+.2f} ±{hs[0, 2]:.2f} (attention uzaklığı {dist[0, 2]:.1f})")
        # güvenilir: gürültü eşiğini ve 2 std'yi geçmeli; head başına kontrol varsa kendi kontrolünü de eşik kadar geçmeli
        with np.errstate(invalid="ignore"):
            good = (hm > noise) & (hm > 2 * hs)
            if cfg["per_head_control"]:
                good &= (hm - cm) > noise
        hits = [f"k{a}h{b} ({hm[a, b]:+.2f})" for a, b in zip(*np.where(good))]
        print("Güvenilir geri kazanım (r > gürültü eşiği, > 2 std" + (", kendi kontrolünden eşik kadar büyük" if cfg["per_head_control"] else "")
              + "): " + (", ".join(hits) if hits else "yok"))
        print(f"Attention uzaklığı – geri kazanım Spearman: {rho_s:+.2f} (p = {p_s:.3f})")
        print("  (+ : uzağa bakan head'ler ortalamaya dönüş bilgisini daha çok taşıyor -> hipotezle uyumlu)")
    print("Katman katman:  " + "  ".join(f"k{li} {lay[li]:+.2f}" for li in LS))
    print("Katman kontrol: " + "  ".join(f"k{li} {lay_c[li]:+.2f}" for li in LS))
    print(f"{L * H} head birlikte: {np.mean(res['all']):+.2f} | kontrol: {np.mean(res['all_control']):+.2f}")
    print(f"Not: {L * H} head birlikte yamalamak modeli alışık olmadığı bir duruma sokabilir; kontrolüyle birlikte okunmalı.")
    if len(cfg["seeds"]) == 1:
        print("Not: tek seed -> std hesaplanamıyor.")

    panels = (["heat"] if per_head else []) + ["layer"] + (["scatter"] if per_head else []) + (["sweep"] if sweep else [])
    widths = {"heat": 1.1, "layer": 1.0 if per_head else 1.6, "scatter": 1.1, "sweep": 1.0}
    fig, axs = plt.subplots(1, len(panels), figsize=(5.2 * len(panels) + (0 if per_head else 2), 4.6),
                            gridspec_kw={"width_ratios": [widths[p] for p in panels]}, squeeze=False)
    ax = dict(zip(panels, axs[0]))
    if per_head:
        hm_s, hs_s = hm[LS], hs[LS]
        lim = max(np.nanmax(np.abs(hm_s)), 1e-6)
        a0 = ax["heat"]
        im = a0.imshow(hm_s, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        if len(LS) * H <= 64:
            for a in range(len(LS)):
                for b in range(H):
                    a0.text(b, a, f"{hm_s[a, b]:+.2f}\n±{hs_s[a, b]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if abs(hm_s[a, b]) > 0.6 * lim else "black")
        a0.set_xticks(range(H)); a0.set_yticks(range(len(LS))); a0.set_yticklabels(LS)
        a0.set_xlabel("head"); a0.set_ylabel("encoder katmanı")
        a0.set_title("Geri kazanım r (tek head yamalanınca)\n1 = ortalamaya dönüş tamamen geri geliyor", fontsize=9)
        fig.colorbar(im, ax=a0, shrink=0.8)

    a1 = ax["layer"]
    x = np.arange(len(LS))
    a1.bar(x - 0.2, lay[LS], 0.4, yerr=lay_s[LS], color="#1b2a4a", capsize=2, label="temizden yama")
    a1.bar(x + 0.2, lay_c[LS], 0.4, yerr=lay_cs[LS], color="#9aa0a8", capsize=2, label="kontrol (başka random walk)")
    a1.bar([len(LS) + 0.8], [np.mean(res["all"])], 0.4, yerr=[np.std(res["all"])], color="#e08a2c", capsize=2)
    a1.bar([len(LS) + 1.2], [np.mean(res["all_control"])], 0.4, yerr=[np.std(res["all_control"])], color="#9aa0a8", capsize=2)
    a1.axhline(0, color="black", lw=0.8)
    a1.set_xticks(list(x) + [len(LS) + 1]); a1.set_xticklabels([f"k{li}" for li in LS] + [f"tümü\n({L * H})"], fontsize=8)
    a1.set_ylabel("geri kazanım r")
    a1.set_title(f"Katman katman yamalama ({H} head birlikte)", fontsize=9)
    a1.legend(frameon=False, fontsize=8)
    a1.spines[["top", "right"]].set_visible(False)

    if per_head:
        a2 = ax["scatter"]
        a2.scatter(dist[ok], hm[ok], color="#1b2a4a", label="temizden yama")
        if cfg["per_head_control"]:
            a2.scatter(dist[ok], cm[ok], color="#9aa0a8", marker="x", label="kontrol")
        if ok.sum() <= 48:
            for a, b in zip(*np.where(ok)):
                a2.annotate(f"k{a}h{b}", (dist[a, b], hm[a, b]), fontsize=6, xytext=(3, 3), textcoords="offset points")
        a2.axhline(0, color="black", lw=0.8)
        a2.set_xlabel("attention uzaklığı (adım; küçük = yerel)")
        a2.set_ylabel("geri kazanım r")
        a2.set_title(f"Yerellik vs geri kazanım · Spearman {rho_s:+.2f} (p = {p_s:.3f})", fontsize=9)
        a2.legend(frameon=False, fontsize=8)
        a2.spines[["top", "right"]].set_visible(False)

    if sweep:
        a3 = ax["sweep"]
        ks = cfg["tail_sweep"]
        a3.errorbar(ks, np.mean(sweep["clean"], 0), yerr=np.std(sweep["clean"], 0), marker="o", color="#1b2a4a",
                    label="geçmiş: AR(1), ortalamaya döner", capsize=3)
        a3.errorbar(ks, np.mean(sweep["corrupt"], 0), yerr=np.std(sweep["corrupt"], 0), marker="s", color="#e08a2c",
                    label="geçmiş: random walk", capsize=3)
        a3.set_xlabel("ortak son değer sayısı K")
        a3.set_ylabel(f"slope (h = {cfg['horizon']}; 0 = ortalamaya döner, 1 = kalıcı)")
        a3.set_title("Hafıza taraması: model geçmişin ne kadarını kullanıyor?", fontsize=9)
        a3.legend(frameon=False, fontsize=8)
        a3.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{cfg['exp_name']} | {cfg['model']} | son {cfg['tail']} değer ortak; geçmiş: AR(1) ρ = {cfg['rho_clean']} "
                 f"vs random walk | h = {cfg['horizon']}", fontsize=10)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig(f"results/figures/{cfg['exp_name']}.png", dpi=150)
    out = {"config": cfg, "results": res, "memory_sweep": sweep, "attention_distance": dist.tolist(),
           "spearman": [float(rho_s), float(p_s)], "noise": float(noise), "minutes": (time.time() - t0) / 60}
    with open(f"results/{cfg['exp_name']}.json", "w") as f:
        json.dump(out, f, indent=2, default=lambda v: None)
    print(f"\nKaydedildi: results/figures/{cfg['exp_name']}.png ve results/{cfg['exp_name']}.json")


if __name__ == "__main__":
    main()
