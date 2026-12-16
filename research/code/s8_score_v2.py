"""s8: uji ulang skor rekomendasi dashboard di semua timeframe, lalu skor versi 2 berbobot bertanda.

Aturan yang diuji sama dengan kotak rekomendasi dashboard:
  sinyal BELI = candle pertama skor naik ke >= batas beli, masuk di open candle berikutnya,
  stop loss 1,5 ATR, target 1 = 1,5 ATR, batas waktu = horizon terpanjang dashboard untuk timeframe itu.
Biaya 0,075% per sisi (spot Binance dengan diskon BNB) dan 0,1% (tanpa diskon).

Skor v2: S = 50 + sum(w_k (X_k - 50)) / sum|w_k|, dengan w_k = rata-rata IC Spearman komponen k
terhadap return satu horizon ke depan di data LATIH ETH (2017-2022), dirata-rata atas 5m, 15m, 1h, 4h.
Batas beli dipilih dari {55, 60, 65, 70} di data VALIDASI ETH (2023-2024), lalu dibaca sekali di data UJI
(2025-2026). BTC tidak dipakai sama sekali untuk memilih apa pun, jadi seluruh periode BTC adalah uji di luar sampel.
Keluaran: results/s8.json
"""
import glob
import gzip
import json
import math
import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import DEFAULT, DEFAULT_W, SPLITS, atr, components, crosses_up, ms, simulate, stats  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TFS = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}
HOLD = {"5m": 72, "15m": 48, "1h": 48, "4h": 42, "1d": 30}       # horizon terpanjang di dashboard
H_IC = {"5m": 24, "15m": 16, "1h": 12, "4h": 18, "1d": 7}         # horizon tengah di dashboard
FEES = (0.00075, 0.001)
NAMES = ["trend", "rsi", "macd", "bb"]


def load(sym, iv):
    cache = f"/tmp/s8_{sym}_{iv}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    rows = []
    for p in sorted(glob.glob(f"{ROOT}/data/{sym}/{iv}/*.csv.gz")):
        with gzip.open(p, "rt") as f:
            next(f)
            for line in f:
                t, o, h, l, c, v = line.rstrip().split(",")
                rows.append((int(t), float(o), float(h), float(l), float(c)))
    a = np.array(rows)
    a = a[np.argsort(a[:, 0])]
    _, u = np.unique(a[:, 0], return_index=True)
    a = a[u]
    d = {k: a[:, i].copy() for i, k in enumerate("tohlc")}
    np.savez(cache, **d)
    return d


def rng(t, sp):
    a, b = SPLITS[sp]
    m = (t >= ms(a)) & (t < ms(b))
    if not m.any():
        return None
    return int(np.argmax(m)), int(len(t) - np.argmax(m[::-1])), int(m.sum())


def v2(comp, w):
    w = np.asarray(w, float)
    return 50 + ((comp - 50) * w[:, None]).sum(0) / np.abs(w).sum()


def trades(d, A, s, th, iv, lo, hi, fee):
    return simulate(d["o"], d["h"], d["l"], d["c"], A, crosses_up(s, th), 1.5, 1.5, HOLD[iv], fee, 1, lo, hi)


def summarize(tr, nb, iv):
    st = stats(tr, nb * TFS[iv] / 60 / 24 / 365)
    if st["n"] > 2:
        r = tr[:, 2]
        g = np.random.default_rng(0)
        st["exp_ci95"] = [float(x) for x in np.percentile([g.choice(r, len(r)).mean() for _ in range(3000)], [2.5, 97.5])]
        st["t"] = float(r.mean() / r.std() * math.sqrt(len(r))) if r.std() > 0 else None
    return {k: (round(v, 6) if isinstance(v, float) and np.isfinite(v) else v) for k, v in st.items()}


def main():
    out = {"meta": dict(hold=HOLD, h_ic=H_IC, fees=FEES, rule="BELI saat skor naik ke >= batas; TP 1,5 ATR, SL 1,5 ATR")}
    data = {(s, iv): load(s, iv) for s in ("ETHUSDT", "BTCUSDT") for iv in TFS}
    comps, atrs = {}, {}
    for k, d in data.items():
        comps[k] = components(d, DEFAULT)
        atrs[k] = atr(d["h"], d["l"], d["c"], 14)
    # IC per komponen (ETH latih)
    ic = {}
    for iv in TFS:
        d = data[("ETHUSDT", iv)]
        c, h = d["c"], H_IC[iv]
        fwd = np.full(len(c), np.nan)
        fwd[:-h] = np.log(c[h:] / c[:-h])
        r = rng(d["t"], "train")
        idx = np.arange(r[0], r[1] - h, h)
        ic[iv] = {}
        for j, nm in enumerate(NAMES):
            x = comps[("ETHUSDT", iv)][j][idx]
            ok = np.isfinite(x) & np.isfinite(fwd[idx])
            rho, p = spearmanr(x[ok], fwd[idx][ok])
            ic[iv][nm] = dict(ic=round(float(rho), 4), p=float(p), n=int(ok.sum()))
    w2 = [float(np.mean([ic[iv][nm]["ic"] for iv in ("5m", "15m", "1h", "4h")])) for nm in NAMES]
    out["ic_train_eth"] = ic
    out["w_v2"] = dict(zip(NAMES, [round(x, 4) for x in w2]))
    # batas beli v2: pilih di validasi ETH, kriteria return rata-rata (biaya 0,075%), minimal 30 transaksi per timeframe
    th_choice = {}
    for iv in TFS:
        d = data[("ETHUSDT", iv)]
        s = v2(comps[("ETHUSDT", iv)], w2)
        r = rng(d["t"], "valid")
        best = None
        for th in (55, 60, 65, 70):
            tr = trades(d, atrs[("ETHUSDT", iv)], s, th, iv, r[0], r[1], FEES[0])
            if len(tr) >= 30 and (best is None or tr[:, 2].mean() > best[1]):
                best = (th, float(tr[:, 2].mean()), len(tr))
        th_choice[iv] = best[0] if best else 65
    out["th_v2"] = th_choice
    res = {}
    for (sym, iv), d in data.items():
        A, comp = atrs[(sym, iv)], comps[(sym, iv)]
        s_old = (comp * (np.array(DEFAULT_W) / sum(DEFAULT_W))[:, None]).sum(0)
        s_new = v2(comp, w2)
        res[f"{sym}|{iv}"] = {}
        for sp in ("train", "valid", "test"):
            r = rng(d["t"], sp)
            if r is None:
                continue
            row = {}
            for fee in FEES:
                row[f"old_fee{fee}"] = summarize(trades(d, A, s_old, 65, iv, r[0], r[1], fee), r[2], iv)
                row[f"v2_fee{fee}"] = summarize(trades(d, A, s_new, th_choice[iv], iv, r[0], r[1], fee), r[2], iv)
            res[f"{sym}|{iv}"][sp] = row
        o, n = res[f"{sym}|{iv}"]["test"]["old_fee0.00075"], res[f"{sym}|{iv}"]["test"]["v2_fee0.00075"]
        print(f"{sym} {iv:3s} uji | lama n={o['n']:4d} win={o['win']:.3f} exp={o['exp']*100:+.3f}% | "
              f"v2(th {th_choice[iv]}) n={n['n']:4d} win={n['win']:.3f} exp={n['exp']*100:+.3f}% CI {[round(x*100,3) for x in n.get('exp_ci95',[0,0])]}", flush=True)
    out["results"] = res
    json.dump(out, open(os.path.join(ROOT, "results", "s8.json"), "w"), indent=1)
    print("w_v2", out["w_v2"], "th", th_choice)


if __name__ == "__main__":
    main()
