"""Indikator bawaan TradingView yang diuji di bab 'Indikator TradingView' (s7).

Semua fungsi menerima array numpy float64 dan mengembalikan array sepanjang input,
dengan NaN di bagian pemanasan. Rumus mengikuti definisi standar TradingView (ta.*).
"""
import numpy as np
from numba import njit

from core import atr, ema, rsi


@njit(cache=True)
def sma(x, p):
    n = len(x)
    o = np.full(n, np.nan)
    s = 0.0
    for i in range(n):
        s += x[i]
        if i >= p:
            s -= x[i - p]
        if i >= p - 1:
            o[i] = s / p
    return o


@njit(cache=True)
def roll_max(x, p):
    n = len(x)
    o = np.full(n, np.nan)
    for i in range(p - 1, n):
        m = x[i]
        for j in range(i - p + 1, i):
            if x[j] > m:
                m = x[j]
        o[i] = m
    return o


@njit(cache=True)
def roll_min(x, p):
    n = len(x)
    o = np.full(n, np.nan)
    for i in range(p - 1, n):
        m = x[i]
        for j in range(i - p + 1, i):
            if x[j] < m:
                m = x[j]
        o[i] = m
    return o


@njit(cache=True)
def cmf(h, l, c, v, p):
    """Chaikin Money Flow."""
    n = len(c)
    mfv = np.zeros(n)
    for i in range(n):
        r = h[i] - l[i]
        mfv[i] = ((c[i] - l[i]) - (h[i] - c[i])) / r * v[i] if r > 0 else 0.0
    o = np.full(n, np.nan)
    a = 0.0
    b = 0.0
    for i in range(n):
        a += mfv[i]
        b += v[i]
        if i >= p:
            a -= mfv[i - p]
            b -= v[i - p]
        if i >= p - 1 and b > 0:
            o[i] = a / b
    return o


@njit(cache=True)
def cci(h, l, c, p):
    """Commodity Channel Index: (TP - SMA(TP)) / (0.015 * mean deviation)."""
    n = len(c)
    tp = (h + l + c) / 3.0
    m = sma(tp, p)
    o = np.full(n, np.nan)
    for i in range(p - 1, n):
        md = 0.0
        for j in range(i - p + 1, i + 1):
            md += abs(tp[j] - m[i])
        md /= p
        o[i] = (tp[i] - m[i]) / (0.015 * md) if md > 0 else 0.0
    return o


def roc(c, p):
    o = np.full(len(c), np.nan)
    o[p:] = 100.0 * (c[p:] / c[:-p] - 1.0)
    return o


@njit(cache=True)
def vwap_session(t, h, l, c, v):
    """VWAP sesi harian (reset 00:00 UTC), seperti ta.vwap dengan anchor 'Session' di kripto."""
    n = len(c)
    o = np.full(n, np.nan)
    day = -1
    pv = 0.0
    vv = 0.0
    for i in range(n):
        d = int(t[i] // 86400000)
        if d != day:
            day = d
            pv = 0.0
            vv = 0.0
        tp = (h[i] + l[i] + c[i]) / 3.0
        pv += tp * v[i]
        vv += v[i]
        o[i] = pv / vv if vv > 0 else tp
    return o


@njit(cache=True)
def supertrend(h, l, c, a, mult):
    """Supertrend (ta.supertrend). Mengembalikan (garis, arah) dengan arah +1 naik, -1 turun."""
    n = len(c)
    st = np.full(n, np.nan)
    dr = np.zeros(n)
    up_prev = np.nan
    dn_prev = np.nan
    for i in range(n):
        if np.isnan(a[i]):
            continue
        mid = (h[i] + l[i]) / 2.0
        up = mid - mult * a[i]
        dn = mid + mult * a[i]
        if not np.isnan(up_prev) and c[i - 1] > up_prev:
            up = max(up, up_prev)
        if not np.isnan(dn_prev) and c[i - 1] < dn_prev:
            dn = min(dn, dn_prev)
        if np.isnan(up_prev):
            d = 1.0
        elif dr[i - 1] < 0 and c[i] > dn_prev:
            d = 1.0
        elif dr[i - 1] > 0 and c[i] < up_prev:
            d = -1.0
        else:
            d = dr[i - 1]
        dr[i] = d
        st[i] = up if d > 0 else dn
        up_prev = up
        dn_prev = dn
    return st, dr


@njit(cache=True)
def dmi(h, l, c, p):
    """+DI, -DI dan ADX dengan perataan Wilder (ta.dmi)."""
    n = len(c)
    pdm = np.zeros(n)
    ndm = np.zeros(n)
    tr = np.zeros(n)
    for i in range(1, n):
        u = h[i] - h[i - 1]
        d = l[i - 1] - l[i]
        pdm[i] = u if (u > d and u > 0) else 0.0
        ndm[i] = d if (d > u and d > 0) else 0.0
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    pdi = np.full(n, np.nan)
    ndi = np.full(n, np.nan)
    adx = np.full(n, np.nan)
    sp = 0.0
    sn = 0.0
    st = 0.0
    dxs = 0.0
    ax = np.nan
    for i in range(1, n):
        if i <= p:
            sp += pdm[i]
            sn += ndm[i]
            st += tr[i]
            if i < p:
                continue
            sp /= p
            sn /= p
            st /= p
        else:
            sp = (sp * (p - 1) + pdm[i]) / p
            sn = (sn * (p - 1) + ndm[i]) / p
            st = (st * (p - 1) + tr[i]) / p
        if st <= 0:
            continue
        pdi[i] = 100 * sp / st
        ndi[i] = 100 * sn / st
        s = pdi[i] + ndi[i]
        dx = 100 * abs(pdi[i] - ndi[i]) / s if s > 0 else 0.0
        k = i - p + 1  # jumlah DX yang sudah ada
        if k <= p:
            dxs += dx
            if k == p:
                ax = dxs / p
                adx[i] = ax
        else:
            ax = (ax * (p - 1) + dx) / p
            adx[i] = ax
    return pdi, ndi, adx


def ichimoku(h, l, c, tn, kn, bn, disp):
    """Ichimoku: tenkan, kijun, dan batas atas/bawah awan yang berlaku pada candle i."""
    ten = (roll_max(h, tn) + roll_min(l, tn)) / 2
    kij = (roll_max(h, kn) + roll_min(l, kn)) / 2
    sa = (ten + kij) / 2
    sb = (roll_max(h, bn) + roll_min(l, bn)) / 2
    sh = lambda x: np.concatenate([np.full(disp, np.nan), x[:-disp]])
    a, b = sh(sa), sh(sb)
    return ten, kij, np.fmax(a, b), np.fmin(a, b)


@njit(cache=True)
def simulate_native(o, h, l, c, a, entry, exitsig, sl_k, max_hold, fee, lo_i, hi_i):
    """Long saja. Keluar di open candle sesudah sinyal keluar indikator, atau di stop loss
    pelindung `sl_k` ATR, atau di close setelah `max_hold` candle. Format keluaran sama dengan
    core.simulate (alasan 0 = sinyal indikator, 1 = SL, 2 = waktu)."""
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
        sl = px - sl_k * a[i]
        last = min(e + max_hold - 1, hi_i - 1)
        j = e
        why = 2
        xp = c[last]
        done = False
        while j <= last:
            if l[j] <= sl:
                xp = o[j] if (o[j] < sl and j > e) else sl
                why = 1
                done = True
                break
            if exitsig[j] and j + 1 <= hi_i - 1:
                j += 1
                xp = o[j]
                why = 0
                done = True
                break
            j += 1
        if not done:
            j = last
            xp = c[last]
        out[k, 0] = i
        out[k, 1] = j
        out[k, 2] = xp / px - 1.0 - 2 * fee
        out[k, 3] = why
        k += 1
        i = j + 1
    return out[:k]


def cross_up(x, y):
    """x memotong ke atas y (y boleh skalar)."""
    y = np.broadcast_to(y, x.shape)
    xp = np.concatenate([[np.nan], x[:-1]])
    yp = np.concatenate([[np.nan], y[:-1]])
    return (x > y) & (xp <= yp)


def cross_dn(x, y):
    y = np.broadcast_to(y, x.shape)
    xp = np.concatenate([[np.nan], x[:-1]])
    yp = np.concatenate([[np.nan], y[:-1]])
    return (x < y) & (xp >= yp)


# ------------------------------------------------------------------ definisi strategi
# Tiap fungsi: (data, ATR14, parameter) -> (sinyal masuk, sinyal keluar bawaan, nilai kontinu untuk IC)

def s_rsi(d, A, p):
    r = rsi(d["c"], p["n"])
    return cross_up(r, p["lo"]), cross_dn(r, p.get("hi", 70)), r


def s_rsi2(d, A, p):
    c = d["c"]
    r = rsi(c, p["n"])
    trend = c > sma(c, p["ma"])
    ent = (r < p["th"]) & trend
    ent = ent & ~np.concatenate([[False], ent[:-1]])
    return ent, c > sma(c, 5), r


def s_cmf(d, A, p):
    x = cmf(d["h"], d["l"], d["c"], d["v"], p["n"])
    return cross_up(x, p["th"]), cross_dn(x, 0.0), x


def s_ichimoku(d, A, p):
    c = d["c"]
    kn = p["k"]
    ten, kij, top, bot = ichimoku(d["h"], d["l"], c, p["t"], kn, 2 * kn, kn)
    ent = cross_up(ten, kij)
    if p.get("cloud", 1):
        ent = ent & (c > top)
    ext = cross_dn(ten, kij) | cross_dn(c, bot)
    return ent, ext, (ten - kij) / A


def s_cci(d, A, p):
    x = cci(d["h"], d["l"], d["c"], p["n"])
    return cross_up(x, p["th"]), cross_dn(x, 100.0), x


def s_roc(d, A, p):
    x = roc(d["c"], p["n"])
    return cross_up(x, p["th"]), cross_dn(x, 0.0), x


def s_vwap(d, A, p):
    vw = vwap_session(d["t"], d["h"], d["l"], d["c"], d["v"])
    z = (d["c"] - vw) / A
    return cross_up(z, p["dev"]), cross_dn(z, 0.0), z


def s_supertrend(d, A, p):
    a = A if p["n"] == 14 else atr(d["h"], d["l"], d["c"], p["n"])
    st, dr = supertrend(d["h"], d["l"], d["c"], a, p["mult"])
    dp = np.concatenate([[0.0], dr[:-1]])
    return (dr > 0) & (dp < 0), (dr < 0) & (dp > 0), dr * (d["c"] - st) / A


def s_adx(d, A, p):
    pdi, ndi, adx = dmi(d["h"], d["l"], d["c"], p["n"])
    return cross_up(pdi, ndi) & (adx > p["adx"]), cross_up(ndi, pdi), pdi - ndi


STRATS = {
    # nama: (fungsi, parameter bawaan TradingView / buku, ruang tuning)
    "RSI": (s_rsi, dict(n=14, lo=30, hi=70), dict(n=("int", 2, 40), lo=("float", 5, 45))),
    "RSI-2 Connors": (s_rsi2, dict(n=2, th=10, ma=200), dict(n=("int", 2, 5), th=("float", 2, 30), ma=("int", 50, 400))),
    "CMF": (s_cmf, dict(n=20, th=0.0), dict(n=("int", 5, 60), th=("float", -0.4, 0.4))),
    "Ichimoku": (s_ichimoku, dict(t=9, k=26, cloud=1), dict(t=("int", 5, 30), k=("int", 15, 90), cloud=("int", 0, 1))),
    "CCI": (s_cci, dict(n=20, th=-100.0), dict(n=("int", 5, 60), th=("float", -300, 0))),
    "ROC": (s_roc, dict(n=9, th=0.0), dict(n=("int", 2, 60), th=("float", -4, 2))),
    "VWAP": (s_vwap, dict(dev=0.0), dict(dev=("float", -4, 1))),
    "Supertrend": (s_supertrend, dict(n=10, mult=3.0), dict(n=("int", 5, 30), mult=("float", 1, 6))),
    "ADX/DMI": (s_adx, dict(n=14, adx=25.0), dict(n=("int", 5, 30), adx=("float", 10, 45))),
}
