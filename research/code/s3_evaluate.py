"""Evaluasi akhir: strategi terpilih (berdasarkan validasi) diuji SEKALI di data uji 2025-2026.

Juga: sensitivitas biaya, kinerja per tahun, Deflated Sharpe Ratio, dan grafik.
"""
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, skew, kurtosis

from core import *

FEES = [0.0, 0.0002, 0.0005, 0.00075, 0.001]


def load_best(iv, obj, rank=0):
    b = json.load(open(f"best_{iv}_{obj}.json"))
    p = b["top"][rank]["params"]
    P = {k: p[k] for k in DEFAULT}
    if P["ema_f"] >= P["ema_s"]:
        P["ema_f"] = max(5, P["ema_s"] // 3)
    W = [p[f"w_{k}"] for k in ("trend", "rsi", "macd", "bb")]
    ex = dict(th=p["th"], tp=p["tp"], sl=p["sl"], hold=p["hold"])
    return P, W, ex, b


def build(iv):
    d = cached(iv)
    return d, atr(d["h"], d["l"], d["c"], 14)


def trades(d, A, P, W, ex, lo, hi, fee):
    comp = components(d, P)
    w = np.array(W, float)
    s = 50 + ((comp - 50) * w[:, None]).sum(0) / max(np.abs(w).sum(), 1e-9)
    ent = crosses_up(s, ex["th"])
    if "gate" in ex:
        ent = ent & (A / d["c"] >= ex["gate"])
    return simulate(d["o"], d["h"], d["l"], d["c"], A, ent, ex["tp"], ex["sl"], ex["hold"], fee, 1, lo, hi)


def rng(t, a, b):
    m = (t >= ms(a)) & (t < ms(b))
    return int(np.argmax(m)), int(len(t) - np.argmax(m[::-1])), m.sum()


def dsr(sr_trade, n_obs, sk, ku, sr_trials):
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014), Sharpe per transaksi (tanpa anualisasi)."""
    N = len(sr_trials)
    v = np.var(sr_trials)
    g = 0.5772156649
    sr0 = math.sqrt(v) * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * math.e)))
    z = (sr_trade - sr0) * math.sqrt(n_obs - 1) / math.sqrt(1 - sk * sr_trade + (ku - 1) / 4 * sr_trade ** 2)
    return float(norm.cdf(z)), float(sr0)


if __name__ == "__main__":
    out = {}
    for iv in ["5m", "15m"]:
        d, A = build(iv)
        t = d["t"]
        per = {"5m": 5, "15m": 15}[iv]
        for obj in ["sharpe", "win80"]:
            try:
                P, W, ex, b = load_best(iv, obj)
            except FileNotFoundError:
                continue
            key = f"{iv}_{obj}"
            res = dict(params=b["top"][0]["params"], train=b["top"][0]["train"], valid=b["top"][0]["valid"], test={}, years={}, fees={})
            lo, hi, nb = rng(t, *SPLITS["test"])
            yrs = nb * per / 60 / 24 / 365
            for fee in FEES:
                tr = trades(d, A, P, W, ex, lo, hi, fee)
                res["fees"][str(fee)] = stats(tr, yrs)
            tr = trades(d, A, P, W, ex, lo, hi, 0.00075)
            res["test"] = stats(tr, yrs)
            res["test"]["exit_mix"] = {k: float((tr[:, 3] == i).mean()) for i, k in enumerate(["tp", "sl", "time"])} if len(tr) else {}
            if len(tr):
                res["test"]["avg_win"] = float(tr[tr[:, 2] > 0, 2].mean()) if (tr[:, 2] > 0).any() else None
                res["test"]["avg_loss"] = float(tr[tr[:, 2] <= 0, 2].mean()) if (tr[:, 2] <= 0).any() else None
            for y in range(2018, 2027):
                a, b2, nb2 = rng(t, f"{y}-01-01", f"{y+1}-01-01")
                if nb2 == 0:
                    continue
                trY = trades(d, A, P, W, ex, a, b2, 0.00075)
                res["years"][y] = {k: v for k, v in stats(trY, nb2 * per / 60 / 24 / 365).items() if k in ("n", "win", "exp", "total")}
            # DSR dari semua trial (Sharpe per transaksi di train)
            trials = json.load(open(f"trials_{iv}_{obj}.json"))
            srs = []
            for tri in trials:
                if tri.get("n", 0) > 30 and tri.get("sharpe") == tri.get("sharpe") and tri.get("per_year"):
                    srs.append(tri["sharpe"] / math.sqrt(tri["per_year"]))
            if len(tr) > 30:
                r = tr[:, 2]
                srt = r.mean() / r.std()
                res["dsr_test"], res["sr0"] = dsr(srt, len(r), float(skew(r)), float(kurtosis(r, fisher=False)), np.array(srs))
            res["n_trials"] = len(trials)
            out[key] = res
            print(key, "TEST:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["test"].items() if k != "exit_mix"}, "DSR", round(res.get("dsr_test", float("nan")), 3))
    json.dump(out, open("s3.json", "w"), indent=1, default=float)

    # grafik 1: frontier win rate vs return per transaksi (semua trial, data train)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for k, iv in enumerate(["5m", "15m"]):
        for obj, col in (("sharpe", "#7a63a0"), ("win80", "#c2255c")):
            try:
                T = json.load(open(f"trials_{iv}_{obj}.json"))
            except FileNotFoundError:
                continue
            x = [tr["win"] * 100 for tr in T if tr.get("n", 0) > 200]
            y = [tr["exp"] * 1e4 for tr in T if tr.get("n", 0) > 200]
            ax[k].scatter(x, y, s=4, alpha=.35, color=col, label=f"objektif {obj}")
        ax[k].axhline(0, color="#333", lw=.8)
        ax[k].axvline(80, color="#c2255c", lw=.8, ls="--")
        ax[k].set_title(f"ETH {iv}: setiap titik = satu percobaan (data latih)")
        ax[k].set_xlabel("Win rate (%)")
    ax[0].set_ylabel("Return bersih per transaksi (basis poin)")
    ax[0].set_ylim(-60, 30)
    ax[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig("fig_frontier.png", dpi=150)
    print("ok")
