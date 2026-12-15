"""
Deney 8-9: Probing – Chronos volatility (oynaklık) ve trend bilgisini içeride temsil ediyor mu?

Deneme 6'daki protokolün aynısı, diğer iki kavram için. Davranış deneylerinde (exp4, exp5):
  - volatility: yüksek σ'da tahmin aralığı fazla dar (σ = 4'te gerçek riskin %66'sı)
  - trend: güçlü trendi küçümsüyor; trend yokken küçük bir trend uyduruyor
Soru: Bu bilgiler encoder'da okunabiliyor mu?

Her kavram için iki probe (encoder'ın her katmanı, token ortalaması):
  A) Regresyon: kavramın parametresi ne kadar iyi okunuyor? (R²)
       volatility: log(σ), σ ~ log-uniform(0.25, 4)      trend: drift ~ U(0, 0.25)
  B) Sınıflandırma (davranışta sorun çıkan ayrım):
       volatility: σ = 2 vs σ = 4                          trend: drift = 0 vs 0.1
Kontroller: karışık etiket, embedding katmanı, rastgele ağırlıklı model (random_weights = True),
veri tavanı = ham veriden klasik istatistik (farkların std'si / farkların ortalaması).

ÖNEMLİ: Burada seriler standardize EDİLMEZ (exp4 ve exp5'teki gibi, seviye 100).
Standardizasyon σ ve drift bilgisini silerdi.
Çalıştırma: aşağıda ACTIVE'i seç, sağ tık -> Run.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ACTIVE = "trend"          # "volatility" | "trend"

CONFIG = {
    "model": "amazon/chronos-t5-tiny",
    "device": "cpu",
    "mu": 100.0,
    "sigma": 1.0,              # trend serilerinin gürültüsü
    "context_length": 200,probe_concepts.py varsayılanı düzeltildi; Sunum I PDF'i son hâline güncellendi (22 slayt)
    "n_regression": 600,
    "n_per_class": 300,
    "batch_size": 100,
    "cv_folds": 5,
    "seed": 0,
    "random_weights": False,   # True: eğitilmemiş aynı mimari (kontrol)
}

CONCEPTS = {
    "volatility": {"exp": "exp8_probe_volatility", "param": "log σ", "classes": (2.0, 4.0), "cls_name": "σ = 2 vs 4"},
    "trend":      {"exp": "exp9_probe_trend",      "param": "drift", "classes": (0.0, 0.1), "cls_name": "drift = 0 vs 0.1"},
}


def random_walk(n, length, mu, steps_sd, drift, rng):
    eps = rng.standard_normal((n, length - 1))
    inc = drift[:, None] + steps_sd[:, None] * eps
    return mu + np.concatenate([np.zeros((n, 1)), np.cumsum(inc, axis=1)], axis=1)


def make_series(concept, values, cfg, rng):
    n, L, mu = len(values), cfg["context_length"], cfg["mu"]
    if concept == "volatility":
        return random_walk(n, L, mu, np.asarray(values, float), np.zeros(n), rng)
    return random_walk(n, L, mu, np.full(n, cfg["sigma"]), np.asarray(values, float), rng)


def data_statistic(concept, x):
    d = np.diff(x, axis=1)
    return (np.log(d.std(1)) if concept == "volatility" else d.mean(1)).reshape(-1, 1)


@torch.no_grad()
def layer_features(pipe, series, batch_size):
    encoder = pipe.model.model.encoder
    feats = None
    for i in range(0, len(series), batch_size):
        ctx = pipe._prepare_and_validate_context(context=torch.tensor(series[i:i + batch_size], dtype=torch.float32))
        ids, mask, _ = pipe.tokenizer.context_input_transform(ctx)
        out = encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True, return_dict=True)
        m = mask.unsqueeze(-1).float()
        pooled = [((h * m).sum(1) / m.sum(1)).numpy() for h in out.hidden_states]
        if feats is None:
            feats = [[] for _ in pooled]
        for k, p in enumerate(pooled):
            feats[k].append(p)
    return [np.concatenate(f) for f in feats]


def main():
    cfg, spec = CONFIG, CONCEPTS[ACTIVE]
    exp = spec["exp"] + ("_random_weights" if cfg["random_weights"] else "")
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(cfg["model"], device_map=cfg["device"], dtype=torch.float32)
    if cfg["random_weights"]:
        from transformers import T5ForConditionalGeneration
        pipe.model.model = T5ForConditionalGeneration(pipe.model.model.config).eval()

    # A) regresyon
    if ACTIVE == "volatility":
        vals = np.exp(rng.uniform(np.log(0.25), np.log(4.0), cfg["n_regression"]))
        target = np.log(vals)
    else:
        vals = rng.uniform(0.0, 0.25, cfg["n_regression"])
        target = vals
    raw_reg = make_series(ACTIVE, vals, cfg, rng)
    X_reg = layer_features(pipe, raw_reg, cfg["batch_size"])

    # B) sınıflandırma
    a, b = spec["classes"]
    n = cfg["n_per_class"]
    cls_vals = np.r_[np.full(n, a), np.full(n, b)]
    y = (cls_vals == b).astype(int)
    raw_cls = make_series(ACTIVE, cls_vals, cfg, rng)
    X_cls = layer_features(pipe, raw_cls, cfg["batch_size"])

    kf = KFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
    skf = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
    ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    logreg = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    shuf_t, shuf_y = rng.permutation(target), rng.permutation(y)

    res = {"layers": [], "r2": [], "r2_std": [], "r2_shuffled": [], "acc": [], "acc_std": [], "acc_shuffled": []}
    print(f"== {exp} | {cfg['model']} | {ACTIVE}")
    print(f"{'katman':<10}{'R2 (' + spec['param'] + ')':>14}{'R2 karışık':>12}{'doğruluk ' + spec['cls_name']:>26}{'karışık':>10}")
    for k in range(len(X_reg)):
        r2 = cross_val_score(ridge(), X_reg[k], target, cv=kf, scoring="r2")
        r2s = cross_val_score(ridge(), X_reg[k], shuf_t, cv=kf, scoring="r2")
        acc = cross_val_score(logreg(), X_cls[k], y, cv=skf, scoring="accuracy")
        accs = cross_val_score(logreg(), X_cls[k], shuf_y, cv=skf, scoring="accuracy")
        name = "embedding" if k == 0 else f"katman {k}"
        res["layers"].append(name)
        for key, v in [("r2", r2), ("r2_shuffled", r2s), ("acc", acc), ("acc_shuffled", accs)]:
            res[key].append(float(v.mean()))
        res["r2_std"].append(float(r2.std()))
        res["acc_std"].append(float(acc.std()))
        print(f"{name:<10}{r2.mean():>10.3f} ±{r2.std():.2f}{r2s.mean():>11.3f}{acc.mean():>20.3f} ±{acc.std():.2f}{accs.mean():>10.3f}")

    r2_ceil = cross_val_score(ridge(), data_statistic(ACTIVE, raw_reg), target, cv=kf, scoring="r2")
    acc_ceil = cross_val_score(logreg(), data_statistic(ACTIVE, raw_cls), y, cv=skf, scoring="accuracy")
    res["data_ceiling_r2"] = float(r2_ceil.mean())
    res["data_ceiling_acc"] = float(acc_ceil.mean())
    stat = "farkların std'si" if ACTIVE == "volatility" else "farkların ortalaması"
    print(f"\nVeri tavanı (klasik istatistik: {stat}): R² {r2_ceil.mean():.3f}, doğruluk {acc_ceil.mean():.3f}")
    print("Şans seviyesi (doğruluk): 0.500")

    x = np.arange(len(res["layers"]))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].errorbar(x, res["r2"], yerr=res["r2_std"], marker="o", lw=2, capsize=3, label="probe")
    ax[0].plot(x, res["r2_shuffled"], "o--", color="0.5", label="kontrol: karışık etiket")
    ax[0].axhline(res["data_ceiling_r2"], color="k", ls=":", label="veri tavanı")
    ax[0].set_title(f"A) {spec['param']} lineer olarak okunabiliyor mu?", fontsize=10)
    ax[0].set_ylabel("çapraz doğrulama R²")
    ax[1].errorbar(x, res["acc"], yerr=res["acc_std"], marker="o", lw=2, capsize=3, label="probe")
    ax[1].plot(x, res["acc_shuffled"], "o--", color="0.5", label="kontrol: karışık etiket")
    ax[1].axhline(res["data_ceiling_acc"], color="k", ls=":", label="veri tavanı")
    ax[1].axhline(0.5, color="0.7", lw=0.8)
    ax[1].set_ylim(0.4, 1.02)
    ax[1].set_title(f"B) {spec['cls_name']} ayırt edilebiliyor mu?", fontsize=10)
    ax[1].set_ylabel("çapraz doğrulama doğruluğu")
    for a_ in ax:
        a_.set_xticks(x)
        a_.set_xticklabels(res["layers"], rotation=30, fontsize=8)
        a_.legend(fontsize=7, loc="center right")
    fig.suptitle(f"{exp} | {cfg['model']} | seviye 100, standardizasyon yok", fontsize=10)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig(f"results/figures/{exp}.png", dpi=150)
    with open(f"results/{exp}.json", "w") as f:
        json.dump({"config": cfg, "concept": ACTIVE, "results": res}, f, indent=2)
    print(f"\nKaydedildi: results/figures/{exp}.png")


if __name__ == "__main__":
    main()
