"""Optimasi parameter skor komposit + aturan exit dengan Optuna (TPE), lalu seleksi di validasi.

Pemakaian: python s2_optimize.py <5m|15m> <objektif: win80|sharpe> <jumlah_trial> [fee_per_sisi]
Hasil: trials_<iv>_<obj>.json (semua trial, untuk Deflated Sharpe Ratio) dan best_<iv>_<obj>.json
"""
import json
import sys
import time

import numpy as np
import optuna

from core import *

iv, obj, NT = sys.argv[1], sys.argv[2], int(sys.argv[3])
FEE = float(sys.argv[4]) if len(sys.argv) > 4 else 0.00075
d = cached(iv)
t = d["t"]
YEARS = {sp: split_mask(t, sp).sum() * {"5m": 5, "15m": 15}[iv] / 60 / 24 / 365 for sp in SPLITS}
RANGE = {sp: (int(np.argmax(split_mask(t, sp))), int(len(t) - np.argmax(split_mask(t, sp)[::-1]))) for sp in SPLITS}
A14 = atr(d["h"], d["l"], d["c"], 14)
import os
HOLD = {"5m": (3, int(os.environ.get("HOLD5", 96))), "15m": (2, int(os.environ.get("HOLD15", 64)))}[iv]
TAG = os.environ.get("TAG", "")
GATE = os.environ.get("GATE") == "1"


def signal_score(P, W):
    comp = components(d, P)
    w = np.array(W, dtype=float)
    s = 50 + ((comp - 50) * w[:, None]).sum(0) / max(np.abs(w).sum(), 1e-9)
    return s


def run(P, W, ex, split):
    s = signal_score(P, W)
    ent = crosses_up(s, ex["th"])
    if "gate" in ex:
        ent = ent & (A14 / d["c"] >= ex["gate"])
    lo, hi = RANGE[split]
    tr = simulate(d["o"], d["h"], d["l"], d["c"], A14, ent, ex["tp"], ex["sl"], ex["hold"], FEE, 1, lo, hi)
    return tr, stats(tr, YEARS[split])


def sample(trial):
    P = dict(
        ema_f=trial.suggest_int("ema_f", 5, 100),
        ema_s=trial.suggest_int("ema_s", 50, 400),
        slope=trial.suggest_int("slope", 1, 12),
        rsi_n=trial.suggest_int("rsi_n", 2, 30),
        rsi_lo=trial.suggest_int("rsi_lo", 5, 45),
        rsi_hi=trial.suggest_int("rsi_hi", 55, 95),
        macd_f=trial.suggest_int("macd_f", 3, 20),
        macd_s=trial.suggest_int("macd_s", 21, 60),
        macd_g=trial.suggest_int("macd_g", 3, 15),
        bb_n=trial.suggest_int("bb_n", 10, 60),
        bb_k=trial.suggest_float("bb_k", 1.0, 3.5),
    )
    if P["ema_f"] >= P["ema_s"]:
        P["ema_f"] = max(5, P["ema_s"] // 3)
    # bobot boleh negatif: komponen ikut-tren bisa dipakai terbalik (kontrarian)
    W = [trial.suggest_float(f"w_{k}", -1, 1) for k in ("trend", "rsi", "macd", "bb")]
    ex = dict(
        th=trial.suggest_float("th", 55, 97),
        tp=trial.suggest_float("tp", 0.2, 4.0, log=True),
        sl=trial.suggest_float("sl", 0.3, 8.0, log=True),
        hold=trial.suggest_int("hold", *HOLD),
    )
    if GATE:
        ex["gate"] = trial.suggest_float("gate", 0.0005, 0.02, log=True)
    return P, W, ex


MIN_PER_YEAR = int(os.environ.get("MINPY", 50))


def objective(trial):
    P, W, ex = sample(trial)
    _, st = run(P, W, ex, "train")
    for k, v in st.items():
        trial.set_user_attr(k, v)
    if st["n"] < MIN_PER_YEAR * YEARS["train"]:
        return -10 + st["n"] / (MIN_PER_YEAR * YEARS["train"])
    if obj == "win80":
        # syarat: win rate >= 80%; di antara yang lolos, maksimalkan rata-rata return per transaksi
        if st["win"] < 0.80:
            return -5 + st["win"]
        return st["exp"] * 1e4  # basis poin per transaksi
    return st["sharpe"]


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=60))
    study.optimize(objective, n_trials=NT)
    trials = [dict(params=tr.params, value=tr.value, **tr.user_attrs) for tr in study.trials]
    json.dump(trials, open(f"trials_{iv}_{obj}{TAG}.json", "w"))
    # seleksi: 20 trial terbaik di train, dinilai di validasi
    top = sorted([tr for tr in study.trials if tr.value is not None], key=lambda x: -x.value)[:20]
    rows = []
    for tr in top:
        p = tr.params
        P = {k: p[k] for k in DEFAULT}
        if P["ema_f"] >= P["ema_s"]:
            P["ema_f"] = max(5, P["ema_s"] // 3)
        W = [p[f"w_{k}"] for k in ("trend", "rsi", "macd", "bb")]
        ex = dict(th=p["th"], tp=p["tp"], sl=p["sl"], hold=p["hold"])
        if "gate" in p:
            ex["gate"] = p["gate"]
        _, sv = run(P, W, ex, "valid")
        rows.append(dict(params=p, train={k: tr.user_attrs[k] for k in ("n", "win", "exp", "pf", "total", "mdd", "sharpe")}, valid=sv))
    def vkey(r):
        v = r["valid"]
        if v["n"] < MIN_PER_YEAR * YEARS["valid"]:
            return -1e9
        if obj == "win80":
            return (v["win"] >= 0.8) * 1e3 + v["exp"] * 1e4
        return v["sharpe"]
    rows.sort(key=lambda r: -vkey(r))
    json.dump(dict(iv=iv, obj=obj, fee=FEE, n_trials=NT, years=YEARS, top=rows), open(f"best_{iv}_{obj}{TAG}.json", "w"), indent=1)
    b = rows[0]
    print(f"{iv} {obj} fee={FEE} trials={NT} {time.time()-t0:.0f}s")
    print(" train:", {k: round(v, 4) if isinstance(v, float) else v for k, v in b["train"].items()})
    print(" valid:", {k: round(v, 4) if isinstance(v, float) else v for k, v in b["valid"].items()})
    print(" params:", {k: round(v, 3) if isinstance(v, float) else v for k, v in b["params"].items()})
