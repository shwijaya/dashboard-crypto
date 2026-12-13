"""Inti riset scalping ETH: pemuatan data, indikator, skor komposit, dan simulator transaksi.

Konvensi:
- Sinyal dihitung pada harga close candle i. Posisi dibuka pada open candle i+1.
- Exit: take profit (TP) dan stop loss (SL) dalam kelipatan ATR saat entry, atau batas waktu
  (keluar di close setelah `max_hold` candle). Bila TP dan SL tersentuh di candle yang sama,
  dianggap SL lebih dulu (asumsi konservatif).
- Biaya transaksi `fee` per sisi (entry dan exit), dalam pecahan (0.00075 = 0,075%).
"""
import glob
import gzip
import os

import numpy as np
from numba import njit

DATA = os.environ.get("ETH_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "ETHUSDT"))
SPLITS = {  # batas waktu dalam milidetik UTC
    "train": ("2017-08-01", "2023-01-01"),
    "valid": ("2023-01-01", "2025-01-01"),
    "test": ("2025-01-01", "2027-01-01"),
}


def load(iv):
    """Muat semua file bulanan satu timeframe menjadi dict array numpy."""
    rows = []
    for p in sorted(glob.glob(f"{DATA}/{iv}/*.csv.gz")):
        with gzip.open(p, "rt") as f:
            next(f)
            for line in f:
                t, o, h, l, c, v = line.rstrip().split(",")
                rows.append((int(t), float(o), float(h), float(l), float(c), float(v)))
    a = np.array(rows, dtype=np.float64)
    a = a[np.argsort(a[:, 0])]
    return {k: a[:, i].copy() for i, k in enumerate("tohlcv")}


def cached(iv):
    """Muat data dari cache .npz (dibuat sekali di folder temp), lebih cepat dari membaca CSV."""
    import tempfile
    p = os.path.join(tempfile.gettempdir(), f"eth_{iv}.npz")
    if not os.path.exists(p):
        np.savez(p, **load(iv))
    return dict(np.load(p))


def ms(d):
    return int(np.datetime64(d, "ms").astype(np.int64))


def split_mask(t, name):
    a, b = SPLITS[name]
    return (t >= ms(a)) & (t < ms(b))


# ---------------------------------------------------------------- indikator
@njit(cache=True)
def ema(x, p):
    n = len(x)
    o = np.full(n, np.nan)
    if n < p:
        return o
    s = 0.0
    for i in range(p):
        s += x[i]
    o[p - 1] = s / p
    k = 2.0 / (p + 1)
    for i in range(p, n):
        o[i] = x[i] * k + o[i - 1] * (1 - k)
    return o


@njit(cache=True)
def rsi(c, p):
    n = len(c)
    o = np.full(n, np.nan)
    g = 0.0
    l = 0.0
    for i in range(1, n):
        d = c[i] - c[i - 1]
        up = d if d > 0 else 0.0
        dn = -d if d < 0 else 0.0
        if i <= p:
            g += up
            l += dn
            if i == p:
                g /= p
                l /= p
                o[i] = 100.0 if l == 0 else 100 - 100 / (1 + g / l)
        else:
            g = (g * (p - 1) + up) / p
            l = (l * (p - 1) + dn) / p
            o[i] = 100.0 if l == 0 else 100 - 100 / (1 + g / l)
    return o


@njit(cache=True)
def atr(h, l, c, p):
    n = len(c)
    o = np.full(n, np.nan)
    s = 0.0
    for i in range(n):
        tr = h[i] - l[i]
        if i > 0:
            tr = max(tr, abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        if i < p:
            s += tr
            if i == p - 1:
                o[i] = s / p
        else:
            o[i] = (o[i - 1] * (p - 1) + tr) / p
    return o


@njit(cache=True)
def bb_pct(c, p, k):
    """Posisi harga di pita Bollinger (0 = pita bawah, 1 = pita atas)."""
    n = len(c)
    o = np.full(n, np.nan)
    s = 0.0
    q = 0.0
    for i in range(n):
        s += c[i]
        q += c[i] * c[i]
        if i >= p:
            s -= c[i - p]
            q -= c[i - p] * c[i - p]
        if i >= p - 1:
            m = s / p
            sd = np.sqrt(max(0.0, q / p - m * m))
            w = 2 * k * sd
            o[i] = (c[i] - (m - k * sd)) / w if w > 0 else 0.5
    return o


def macd_hist(c, f, s, g):
    m = ema(c, f) - ema(c, s)
    st = np.argmax(~np.isnan(m))
    sig = np.full(len(c), np.nan)
    sig[st:] = ema(m[st:], g)
    return m - sig


def components(d, P):
    """Empat komponen skor 0..100 sesuai rumus dashboard, dengan parameter P."""
    c = d["c"]
    ef, es = ema(c, P["ema_f"]), ema(c, P["ema_s"])
    lb = P["slope"]
    ef_prev = np.concatenate([np.full(lb, np.nan), ef[:-lb]])
    trend = ((c > es).astype(float) + (ef > es) + (ef > ef_prev)) / 3 * 100
    r = rsi(c, P["rsi_n"])
    lo, hi = P["rsi_lo"], P["rsi_hi"]
    rs = np.clip((hi - r) / (hi - lo), 0, 1) * 100
    h = macd_hist(c, P["macd_f"], P["macd_s"], P["macd_g"])
    hp = np.concatenate([[np.nan], h[:-1]])
    mac = (h > 0) * 50.0 + (h > hp) * 50.0
    bb = np.clip(1 - bb_pct(c, P["bb_n"], P["bb_k"]), 0, 1) * 100
    warm = max(P["ema_s"], P["macd_s"] + P["macd_g"], P["bb_n"], P["rsi_n"]) + lb + 5
    comp = np.vstack([trend, rs, mac, bb])
    comp[:, :warm] = np.nan
    return comp


def score(comp, w):
    w = np.asarray(w, dtype=float)
    return (comp * (w / w.sum())[:, None]).sum(0)


# ---------------------------------------------------------------- simulator
@njit(cache=True)
def simulate(o, h, l, c, a, entry, tp_k, sl_k, max_hold, fee, side, lo_i, hi_i):
    """Satu posisi pada satu waktu. entry[i]=True berarti sinyal pada close i.

    side: +1 long, -1 short. Hanya sinyal dengan indeks di [lo_i, hi_i) yang dipakai,
    dan posisi wajib selesai sebelum hi_i (data periode lain tidak bocor).
    Mengembalikan array (indeks entry, indeks exit, return bersih, alasan exit 0=TP 1=SL 2=waktu).
    """
    n = len(c)
    out = np.empty((n // 2 + 1, 4))
    k = 0
    i = lo_i
    while i < hi_i - 2:
        if not entry[i] or np.isnan(a[i]):
            i += 1
            continue
        e = i + 1
        px = o[e]
        tp = px + side * tp_k * a[i]
        sl = px - side * sl_k * a[i]
        j = e
        why = 2
        xp = c[min(e + max_hold - 1, hi_i - 1)]
        last = min(e + max_hold - 1, hi_i - 1)
        while j <= last:
            if side > 0:
                hit_sl = l[j] <= sl
                hit_tp = h[j] >= tp
            else:
                hit_sl = h[j] >= sl
                hit_tp = l[j] <= tp
            if hit_sl:
                xp = sl
                why = 1
                # gap melewati SL: keluar di open bila open sudah lebih buruk
                if side > 0 and o[j] < sl and j > e:
                    xp = o[j]
                if side < 0 and o[j] > sl and j > e:
                    xp = o[j]
                break
            if hit_tp:
                xp = tp
                why = 0
                break
            j += 1
        if j > last:
            j = last
            xp = c[last]
        ret = side * (xp / px - 1.0) - 2 * fee
        out[k, 0] = i
        out[k, 1] = j
        out[k, 2] = ret
        out[k, 3] = why
        k += 1
        i = j + 1
    return out[:k]


def crosses_up(s, th):
    prev = np.concatenate([[np.nan], s[:-1]])
    return (s >= th) & ~(prev >= th)


def stats(tr, years):
    """Ringkasan kinerja dari array transaksi simulate()."""
    if len(tr) == 0:
        return dict(n=0, win=np.nan, exp=np.nan, pf=np.nan, total=np.nan, mdd=np.nan, sharpe=np.nan, per_year=0)
    r = tr[:, 2]
    eq = np.cumsum(np.log1p(r))
    peak = np.maximum.accumulate(np.concatenate([[0], eq]))[1:]
    mdd = float(np.max(peak - eq)) if len(eq) else 0.0
    gp, gl = r[r > 0].sum(), -r[r < 0].sum()
    tpy = len(r) / years
    sh = r.mean() / r.std() * np.sqrt(tpy) if r.std() > 0 else np.nan
    return dict(
        n=int(len(r)), win=float((r > 0).mean()), exp=float(r.mean()), pf=float(gp / gl) if gl > 0 else np.inf,
        total=float(np.expm1(eq[-1])), mdd=float(1 - np.exp(-mdd)), sharpe=float(sh), per_year=float(tpy),
    )


DEFAULT = dict(ema_f=50, ema_s=200, slope=6, rsi_n=14, rsi_lo=30, rsi_hi=70,
               macd_f=12, macd_s=26, macd_g=9, bb_n=20, bb_k=2.0)
DEFAULT_W = (0.30, 0.25, 0.25, 0.20)
