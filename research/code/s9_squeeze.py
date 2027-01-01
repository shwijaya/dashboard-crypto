"""s9: evaluasi Squeeze Momentum Strategy [LazyBear + PineIndicators] untuk long dan short.

Halaman strategi: masuk saat squeeze baru lepas, momentum searah dan menguat, harga di sisi yang sesuai dari EMA 100,
close searah; keluar saat momentum melemah. Syarat "momentum di titik terendah/tertinggi 100 candle" bertentangan dengan
"momentum naik/turun dari candle sebelumnya", jadi diuji tiga bacaan: L (harfiah), T (tanpa syarat itu),
S (momentum masih di bawah setengah puncak 100 candle).
Sinyal di penutupan candle, eksekusi di open berikutnya, satu posisi, stop loss dicek lebih dulu dari target.
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/dashboard-crypto/scripts")
import journal as J
R = "/home/claude/research-data/research/data"
FEE = {1: J.FEE, -1: J.FEE_SHORT}
T25, T23 = J.ms_of("2025-01-01"), J.ms_of("2023-01-01")

def squeeze(d, bb=1.5, kc=1.5, n=20):
    h, l, c = (pd.Series(d[k]) for k in "hlc")
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    on = (bb * c.rolling(n).std(ddof=0) < kc * tr.rolling(n).mean())
    y = (c - ((h.rolling(n).max() + l.rolling(n).min()) / 2 + c.rolling(n).mean()) / 2).values
    x = np.arange(n); w = 1 / n + (x - x.mean()) * (n - 1 - x.mean()) / ((x - x.mean()) ** 2).sum()
    v = np.full(len(y), np.nan); v[n - 1:] = np.convolve(y, w[::-1], "valid")
    return on.values, v

def entries(d, on, v, mode):
    c = d["c"]; e = J.ema(c, 100); p = np.r_[np.nan, v[:-1]]; pc = np.r_[np.nan, c[:-1]]
    rel = ~on & np.r_[False, on[:-1]] & np.isfinite(p)
    s = pd.Series(v); hi, lo = s.rolling(100).max().values, s.rolling(100).min().values
    L = rel & (v > p) & (v > 0) & (c > e) & (c > pc); S = rel & (v < p) & (v < 0) & (c < e) & (c < pc)
    if mode == "L": L &= v <= lo; S &= v >= hi
    if mode == "S": L &= v <= .5 * hi; S &= v >= .5 * lo
    return L, S

def sim(d, a, v, sig, side, ex, hold):
    o, h, l, c = (d[k] for k in "ohlc"); n = len(c); out = []; free = 0
    for i in np.flatnonzero(sig):
        if i < free or i + 1 >= n or not a[i] > 0: continue
        e = i + 1; px = o[e]; sl = px - side * 1.5 * a[i] if ex != "mom" else None
        tp = px + side * {"tp1": 1.5, "tp2": 3}[ex] * a[i] if ex[:2] == "tp" else None
        j = e; xp = None
        while j < n:
            if sl is not None and (l[j] <= sl if side > 0 else h[j] >= sl):
                xp = (min if side > 0 else max)(o[j], sl) if j > e else sl; k = j; break
            if tp is not None and (h[j] >= tp if side > 0 else l[j] <= tp): xp = tp; k = j; break
            if tp is not None: q = j - e + 1 >= hold
            elif ex == "zero": q = side * v[j] < 0
            else: q = side * (v[j] - v[j - 1]) < 0
            if q:
                if j + 1 >= n: break
                xp = o[j + 1]; k = j; break
            j += 1
        if xp is None: break
        out.append((d["t"][i], side * (xp / px - 1) - 2 * FEE[side], k - e + 1)); free = k + 1 if tp is not None or sl is not None else k
    return out

def st(tr):
    if not tr: return [0, None, None, None]
    r = np.array([x[1] for x in tr]); return [len(r), round(float((r > 0).mean()), 4), round(float(r.mean()), 6), round(float(r.std(ddof=1) / len(r) ** .5), 6) if len(r) > 1 else None]

if __name__ == "__main__":
    res = {}
    for sym in J.SYMBOLS:
        for iv, (ms, hold, nm) in J.TFS.items():
            d = J.load(R, sym, iv, 0); a = J.atr_series(d["h"], d["l"], d["c"]); yr = d["t"][-1] - 365 * 864e5
            for bb in (1.5, 2.0):
                on, v = squeeze(d, bb)
                for mode in "LTS":
                    LS = entries(d, on, v, mode)
                    for side, sig in ((1, LS[0]), (-1, LS[1])):
                        for ex in ("mom", "momsl", "zero", "tp1", "tp2"):
                            tr = sim(d, a, v, sig, side, ex, hold)
                            res[f"{sym[:3]}|{iv}|bb{bb}|{mode}|{'long' if side > 0 else 'short'}|{ex}"] = dict(
                                all=st(tr), train=st([x for x in tr if x[0] < T23]), valid=st([x for x in tr if T23 <= x[0] < T25]),
                                test=st([x for x in tr if x[0] >= T25]), y1=st([x for x in tr if x[0] >= yr]),
                                bars=round(float(np.mean([x[2] for x in tr])), 1) if tr else None, gross=round(float(np.mean([x[1] for x in tr])) + 2 * FEE[side], 6) if tr else None)
            print(sym, iv, flush=True)
    json.dump(res, open("/home/claude/research-data/research/results/s9_squeeze.json", "w"), indent=0)
