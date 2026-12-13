"""s7: uji indikator bawaan TradingView pada ETH 5m dan 15m.

Tiga uji per indikator dan timeframe:
  A. Information Coefficient (IC Spearman) nilai indikator terhadap return 1 jam ke depan.
  B. Aturan buku (parameter bawaan TradingView) dengan dua cara keluar:
       - 'atr11'  : TP = SL = 1,5 ATR, batas waktu 4 jam (sama dengan baseline dashboard di s0)
       - 'native' : keluar pada sinyal kebalikan indikator, SL pelindung 3 ATR, batas waktu 1 hari
     dibandingkan dengan entri acak (frekuensi sinyal sama, cara keluar sama, 200 ulangan).
  C. Tuning Optuna TPE di data latih (2017-2022), lalu dibaca di validasi (2023-24) dan uji (2025-26).
Keluaran: results/s7.json dan results/s7_trials.json.gz
"""
import gzip
import json
import math
import os
import sys
import time

import numpy as np
import optuna
from scipy.stats import kurtosis, skew, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import SPLITS, atr, cached, ms, simulate, stats  # noqa: E402
from s3_evaluate import dsr  # noqa: E402
import tv_ind as T  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
FEE_SPOT, FEE_FUT = 0.00075, 0.0002
N_RAND = int(os.environ.get("S7_RAND", 200))
N_TRIALS = int(os.environ.get("S7_TRIALS", 150))
BAR_MIN = {"5m": 5, "15m": 15}
H_IC = {"5m": 12, "15m": 4}            # 1 jam ke depan
HOLD_ATR = {"5m": 48, "15m": 16}        # 4 jam
HOLD_NAT = {"5m": 288, "15m": 96}       # 1 hari


def rng_idx(t, a, b):
    m = (t >= ms(a)) & (t < ms(b))
    return int(np.argmax(m)), int(len(t) - np.argmax(m[::-1])), int(m.sum())


def years(nb, iv):
    return nb * BAR_MIN[iv] / 60 / 24 / 365


def run(d, A, ent, ext, scheme, iv, lo, hi, fee, tp=1.5, sl=1.5, hold=None):
    if scheme == "atr11":
        return simulate(d["o"], d["h"], d["l"], d["c"], A, ent, tp, sl, hold or HOLD_ATR[iv], fee, 1, lo, hi)
    return T.simulate_native(d["o"], d["h"], d["l"], d["c"], A, ent, ext, 3.0, HOLD_NAT[iv], fee, lo, hi)


def rnd(x):
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main():
    t_start = time.time()
    periods = {"full": ("2017-08-01", "2027-01-01"), **SPLITS}
    out = {"meta": dict(fee_spot=FEE_SPOT, fee_fut=FEE_FUT, n_rand=N_RAND, n_trials=N_TRIALS,
                        hold_atr=HOLD_ATR, hold_native=HOLD_NAT, h_ic=H_IC, periods=periods)}
    all_trials = {}
    for iv in ["5m", "15m"]:
        d = cached(iv)
        A = atr(d["h"], d["l"], d["c"], 14)
        t, c = d["t"], d["c"]
        idx = {k: rng_idx(t, *v) for k, v in periods.items()}
        h = H_IC[iv]
        fwd = np.full(len(c), np.nan)
        fwd[:-h] = np.log(c[h:] / c[:-h])
        out[iv] = {}
        for name, (f, p0, space) in T.STRATS.items():
            r = {}
            ent, ext, x = f(d, A, p0)
            # ---- A. IC (sampel tiap h candle agar return tidak tumpang tindih)
            r["ic"] = {}
            for sp in ("train", "test"):
                lo, hi, _ = idx[sp]
                s = np.arange(lo, hi - h, h)
                ok = np.isfinite(x[s]) & np.isfinite(fwd[s])
                rho, pv = spearmanr(x[s][ok], fwd[s][ok])
                r["ic"][sp] = dict(ic=rho, p=pv, n=int(ok.sum()))
            # ---- B. aturan buku vs entri acak
            r["book"] = {}
            g = np.random.default_rng(42)
            for scheme in ("atr11", "native"):
                r["book"][scheme] = {}
                for sp in ("full", "test"):
                    lo, hi, nb = idx[sp]
                    tr = run(d, A, ent, ext, scheme, iv, lo, hi, FEE_SPOT)
                    st = stats(tr, years(nb, iv))
                    st["exp_fut"] = float(tr[:, 2].mean() + 2 * (FEE_SPOT - FEE_FUT)) if len(tr) else np.nan
                    pr = ent[lo:hi].mean()
                    wins, exps = [], []
                    for _ in range(N_RAND):
                        er = np.zeros(len(c), bool)
                        er[lo:hi] = g.random(hi - lo) < pr
                        trr = run(d, A, er, ext, scheme, iv, lo, hi, FEE_SPOT)
                        if len(trr):
                            wins.append((trr[:, 2] > 0).mean())
                            exps.append(trr[:, 2].mean())
                    wins, exps = np.array(wins), np.array(exps)
                    st["rand_win_mean"] = float(wins.mean())
                    st["rand_win_sd"] = float(wins.std())
                    st["rand_exp_mean"] = float(exps.mean())
                    st["p_win"] = float((wins >= st["win"]).mean()) if st["n"] else np.nan
                    st["p_exp"] = float((exps >= st["exp"]).mean()) if st["n"] else np.nan
                    st["win_ci95"] = [float(v) for v in np.percentile(
                        [(g.choice(tr[:, 2], len(tr)) > 0).mean() for _ in range(1000)], [2.5, 97.5])] if st["n"] > 1 else None
                    r["book"][scheme][sp] = st
            # ---- C. tuning di data latih
            lo_t, hi_t, nb_t = idx["train"]

            def build(trial):
                p = {}
                for k, (typ, a, b) in space.items():
                    p[k] = trial.suggest_int(k, a, b) if typ == "int" else trial.suggest_float(k, a, b)
                if name == "RSI":
                    p["hi"] = 70
                ex = dict(tp=trial.suggest_float("tp", 0.5, 4.0), sl=trial.suggest_float("sl", 0.5, 8.0),
                          hold=trial.suggest_int("hold", 3, 96), gate=trial.suggest_float("gate", 0.0, 0.01))
                return p, ex

            def signals(p, ex):
                e, _, _ = f(d, A, p)
                return e & (A / c >= ex["gate"])

            rec = []

            def objective(trial):
                p, ex = build(trial)
                tr = run(d, A, signals(p, ex), None, "atr11", iv, lo_t, hi_t, FEE_FUT, ex["tp"], ex["sl"], ex["hold"])
                st = stats(tr, years(nb_t, iv))
                rec.append(dict(n=st["n"], win=st["win"], exp=st["exp"],
                                sr=(tr[:, 2].mean() / tr[:, 2].std()) if st["n"] > 30 and tr[:, 2].std() > 0 else None))
                if st["n"] < 150:
                    return -1.0 + st["n"] / 1e4
                return st["exp"]

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
            study.optimize(objective, n_trials=N_TRIALS)
            p, ex = build(optuna.trial.FixedTrial(study.best_params))
            ent_b = signals(p, ex)
            tun = dict(params=study.best_params)
            for sp in ("train", "valid", "test"):
                lo, hi, nb = idx[sp]
                for fee, tag in ((FEE_FUT, "fut"), (FEE_SPOT, "spot")):
                    tr = run(d, A, ent_b, None, "atr11", iv, lo, hi, fee, ex["tp"], ex["sl"], ex["hold"])
                    st = stats(tr, years(nb, iv))
                    if sp == "test" and st["n"] > 2:
                        rr = tr[:, 2]
                        gb = np.random.default_rng(0)
                        st["exp_ci95"] = [float(v) for v in np.percentile([gb.choice(rr, len(rr)).mean() for _ in range(5000)], [2.5, 97.5])]
                        st["win_ci95"] = [float(v) for v in np.percentile([(gb.choice(rr, len(rr)) > 0).mean() for _ in range(5000)], [2.5, 97.5])]
                        st["t_stat"] = float(rr.mean() / rr.std() * math.sqrt(len(rr))) if rr.std() > 0 else None
                        srs = np.array([q["sr"] for q in rec if q["sr"] is not None])
                        if len(srs) > 10 and rr.std() > 0:
                            st["dsr"] = dsr(rr.mean() / rr.std(), len(rr), float(skew(rr)), float(kurtosis(rr, fisher=False)), srs)[0]
                    tun[f"{sp}_{tag}"] = st
            r["tuned"] = tun
            all_trials[f"{iv}|{name}"] = rec
            out[iv][name] = r
            b = r["book"]["atr11"]["test"]
            tt = tun["test_fut"]
            print(f"[{time.time()-t_start:6.0f}s] {iv} {name:14s} IC tr {r['ic']['train']['ic']:+.3f} te {r['ic']['test']['ic']:+.3f} | "
                  f"buku atr11 uji n={b['n']} win={b['win']:.3f} acak={b['rand_win_mean']:.3f} p={b['p_win']:.2f} exp={b['exp']*1e4:.1f}bp | "
                  f"tuning uji n={tt['n']} win={tt['win']:.3f} exp={tt['exp']*1e4 if tt['n'] else float('nan'):.1f}bp", flush=True)
            json.dump(rnd(out), open(os.path.join(RES, "s7.json"), "w"), indent=1)
    with gzip.open(os.path.join(RES, "trials", "s7_trials.json.gz"), "wt") as fz:
        json.dump(rnd(all_trials), fz)
    print("selesai", round(time.time() - t_start), "detik")


if __name__ == "__main__":
    main()
