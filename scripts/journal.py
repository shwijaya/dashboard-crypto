"""Jurnal paper trading otomatis untuk Radar Kripto.

Dijalankan oleh GitHub Actions setiap kali data diperbarui (tiap jam). Skrip membaca CSV candle yang
sudah tutup di folder data, menghitung ulang sinyal dengan rumus yang sama persis dengan dashboard,
lalu mencatat setiap sinyal BELI sejak tanggal mulai jurnal beserta hasilnya:

- Skor dashboard (BTC dan ETH, 5 menit sampai 1 hari): sinyal BELI saat skor naik ke >= 65.
  Masuk di harga buka candle berikutnya, stop loss dan target 1,5 ATR(14), ditutup paling lambat
  di horizon terpanjang timeframe itu (sama dengan uji historis di kotak rekomendasi).
- CCI 5 menit hasil riset: CCI(50) naik melewati -250,53 saat ATR(14) minimal 0,998% harga.
  Masuk di harga tutup candle sinyal, target 2,4363 ATR, stop loss 7,4089 ATR, paling lambat 68 candle.

- Squeeze Momentum (Fitur 4), Stoch RSI (Fitur 5) dan kombinasi keduanya (Fitur 6), long dan short. Masuk dan keluar
  di harga buka candle sesudah sinyal; lihat signal_rules(). Ditambahkan 1 Januari 2027, dihitung sejak tanggal mulai jurnal.

Satu posisi pada satu waktu per aturan, aset dan timeframe. Return dihitung setelah biaya 0,075% per sisi.
Jurnal dihitung ulang dari awal setiap kali dijalankan, jadi tidak butuh penyimpanan state.

Notifikasi Telegram (opsional): isi secret TELEGRAM_BOT_TOKEN dan TELEGRAM_CHAT_ID di repo.
Skrip membandingkan jurnal baru dengan jurnal yang sudah terbit di situs, lalu mengirim pesan untuk
sinyal baru dan posisi yang baru selesai.

Pemakaian:
    python scripts/journal.py --data _site/data --prev-url https://<owner>.github.io/<repo>/data/journal.json
"""
import argparse
import csv
import glob
import gzip
import json
import math
import os
import time
import urllib.parse
import urllib.request

import numpy as np

START = "2026-12-16"                       # awal paper trading
FEE = 0.00075                              # long: spot dengan BNB, per sisi
FEE_SHORT = 0.0005                         # short: futures USDT-M taker, per sisi; funding belum dihitung
LO = 35
FIB = dict(len=5, k=3, entry=0.62, zone=0.79, buf=0.1)  # pivot 5 candle, swing minimal 3 ATR (sama dengan FIBP di index.html)
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
TFS = {"5m": (3e5, 72, "5 menit"), "15m": (9e5, 48, "15 menit"), "1h": (36e5, 48, "1 jam"),
       "4h": (144e5, 42, "4 jam"), "1d": (864e5, 30, "1 hari")}   # ms per candle, batas waktu (candle), nama
WARM = 3000                                # candle pemanasan sebelum tanggal mulai
HI = 65
CCI = dict(n=50, th=-250.53, gate=0.009979, tp=2.4363, sl=7.4089, hold=68)
OBP = dict(len=5, disp=1.5)               # sama dengan OBP di index.html
OB_RULE = dict(buf=0.1, rr=2.0)           # stop loss 0,1 ATR di bawah zona, target 2 kali risiko


def ms_of(day):
    return int(time.mktime(time.strptime(day, "%Y-%m-%d")) - time.timezone) * 1000


def load(data, sym, iv, start_ms):
    """Candle yang sudah tutup, cukup untuk pemanasan, sebagai float32 seperti di browser."""
    ms = TFS[iv][0]
    need = start_ms - WARM * ms
    rows = []
    for p in sorted(glob.glob(os.path.join(data, sym, iv, "*.csv.gz"))):
        m = os.path.basename(p)[:7]
        y, mo = int(m[:4]), int(m[5:7])
        end = ms_of(f"{y + (mo == 12)}-{mo % 12 + 1:02d}-01")
        if end < need:
            continue
        with gzip.open(p, "rt") as f:
            next(f, None)
            for line in f:
                q = line.split(",")
                rows.append((int(q[0]), float(q[1]), float(q[2]), float(q[3]), float(q[4])))
    if not rows:
        return None
    a = np.array(sorted(set(rows)))
    d = {"t": a[:, 0]}
    for i, k in enumerate("ohlc", 1):
        d[k] = a[:, i].astype(np.float32).astype(np.float64)
    return d


def score_series(c):
    """Salinan langsung scoreSeries() di index.html."""
    n = len(c)
    out = np.full(n, np.nan)
    k50, k200, k12, k26, k9 = 2 / 51, 2 / 201, 2 / 13, 2 / 27, 2 / 10
    e50 = e200 = e12 = e26 = 0.0
    sig = math.nan
    s50 = s200 = s12 = s26 = sm = 0.0
    mc = 0
    g = ls = 0.0
    rsi = math.nan
    h_prev = math.nan
    sum20 = sq20 = 0.0
    e50h = [0.0] * 7
    for i in range(n):
        x = c[i]
        if i < 50:
            s50 += x
            if i == 49:
                e50 = s50 / 50
        else:
            e50 = x * k50 + e50 * (1 - k50)
        if i < 200:
            s200 += x
            if i == 199:
                e200 = s200 / 200
        else:
            e200 = x * k200 + e200 * (1 - k200)
        if i < 12:
            s12 += x
            if i == 11:
                e12 = s12 / 12
        else:
            e12 = x * k12 + e12 * (1 - k12)
        if i < 26:
            s26 += x
            if i == 25:
                e26 = s26 / 26
        else:
            e26 = x * k26 + e26 * (1 - k26)
        hist = math.nan
        if i >= 25:
            m = e12 - e26
            mc += 1
            if mc <= 9:
                sm += m
                if mc == 9:
                    sig = sm / 9
            else:
                sig = m * k9 + sig * (1 - k9)
            if mc >= 9:
                hist = m - sig
        if i >= 1:
            dlt = x - c[i - 1]
            up, dn = max(dlt, 0.0), max(-dlt, 0.0)
            if i <= 14:
                g += up
                ls += dn
                if i == 14:
                    g /= 14
                    ls /= 14
                    rsi = 100 if ls == 0 else 100 - 100 / (1 + g / ls)
            else:
                g = (g * 13 + up) / 14
                ls = (ls * 13 + dn) / 14
                rsi = 100 if ls == 0 else 100 - 100 / (1 + g / ls)
        sum20 += x
        sq20 += x * x
        if i >= 20:
            y = c[i - 20]
            sum20 -= y
            sq20 -= y * y
        e50h[i % 7] = e50
        if i >= 210 and hist == hist and h_prev == h_prev:
            mid = sum20 / 20
            sd = math.sqrt(max(0.0, sq20 / 20 - mid * mid))
            up_b, lo_b = mid + 2 * sd, mid - 2 * sd
            pb = (x - lo_b) / ((up_b - lo_b) or 1)
            tr = ((x > e200) + (e50 > e200) + (e50 > e50h[(i - 6) % 7])) / 3 * 100
            r = min(1, max(0, (70 - rsi) / 40)) * 100
            mac = (50 if hist > 0 else 0) + (50 if hist > h_prev else 0)
            bb = min(1, max(0, 1 - pb)) * 100
            out[i] = 0.30 * tr + 0.25 * r + 0.25 * mac + 0.20 * bb
        h_prev = hist
    return out


def atr_series(h, l, c, p=14):
    n = len(c)
    a = np.full(n, np.nan)
    s = 0.0
    for i in range(n):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) if i else h[i] - l[i]
        if i < p:
            s += tr
            if i == p - 1:
                a[i] = s / p
        else:
            a[i] = (a[i - 1] * (p - 1) + tr) / p
    return a


def cci_series(h, l, c, p):
    tp = (h + l + c) / 3
    out = np.full(len(c), np.nan)
    for i in range(p - 1, len(c)):
        w = tp[i - p + 1:i + 1]
        m = w.mean()
        md = np.abs(w - m).mean()
        out[i] = (tp[i] - m) / (0.015 * md) if md > 0 else 0.0
    return out


def bull_ob_zones(d, a):
    """Zona Extreme Order Block beli, salinan logika extremeOB() di index.html.
    Mengembalikan daftar (at, top, bot): zona dikenali saat candle `at` tutup."""
    import numpy as np
    h, l, o, c = d["h"], d["l"], d["o"], d["c"]
    n, L = len(c), OBP["len"]
    if n < 4 * L:
        return []
    w = 2 * L + 1
    win_h = np.lib.stride_tricks.sliding_window_view(h, w)
    win_l = np.lib.stride_tricks.sliding_window_view(l, w)
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    ctr = slice(L, n - L)
    ph[ctr] = (h[ctr] > win_h[:, :L].max(1)) & (h[ctr] >= win_h[:, L + 1:].max(1))
    pl[ctr] = (l[ctr] < win_l[:, :L].min(1)) & (l[ctr] <= win_l[:, L + 1:].min(1))
    zones = []
    sh = None                              # [indeks pivot, nilai, sudah dipakai]
    for i in range(L, n):
        p = i - L
        if p >= L and ph[p]:
            sh = [p, h[p], False]
        if a[i] != a[i]:
            continue
        if sh is not None and not sh[2] and c[i] > sh[1]:
            sh[2] = True
            m = sh[0] + int(np.argmin(l[sh[0]:i + 1]))
            if c[i] - l[m] >= OBP["disp"] * a[i]:
                k = m
                while k > max(0, m - 2 * L) and not (c[k] < o[k]):
                    k -= 1
                if not (c[k] < o[k]):
                    k = m
                zones.append((i, float(h[k]), float(l[k])))
    return zones


def ob_trades(d, a, hold, start_i=0):
    """Aturan beli Order Block: sentuhan pertama zona beli yang candle-nya tidak tutup di bawah zona.
    Masuk di open candle berikutnya, stop loss di bawah zona, target 2 kali risiko, batas waktu `hold` candle.
    Mengembalikan daftar (i_sinyal, top, bot, entry, tp, sl, status, j_keluar, harga_keluar)."""
    import heapq
    zones = bull_ob_zones(d, a)
    h, l, o, c = d["h"], d["l"], d["o"], d["c"]
    n = len(c)
    heap, zi, out, busy_until = [], 0, [], -1
    for i in range(n):
        touched = []
        while heap and -heap[0][0] >= l[i]:
            _, bot, at = heapq.heappop(heap)
            touched.append((bot, -_))
        while zi < len(zones) and zones[zi][0] <= i:
            at, top, bot = zones[zi]
            heapq.heappush(heap, (-top, bot, at))
            zi += 1
        live = [(bot, top) for bot, top in touched if c[i] >= bot]
        if not live or i <= busy_until or i < start_i or i + 1 >= n or a[i] != a[i]:
            continue
        bot, top = max(live)
        px = round(float(o[i + 1]), 2)
        sl = bot - OB_RULE["buf"] * a[i]
        if px <= sl:
            continue
        tp = px + OB_RULE["rr"] * (px - sl)
        st, j, xp = follow(d, i + 1, px, tp, sl, i + hold, True)
        out.append((i, top, bot, px, tp, sl, st, j, xp))
        if j is None:
            break
        busy_until = j
    return out


def bear_ob_zones(d, a):
    """Zona Extreme Order Block jual, salinan cabang d=-1 di extremeOB() index.html: (at, top, bot)."""
    import numpy as np
    h, l, o, c = d["h"], d["l"], d["o"], d["c"]
    n, L = len(c), OBP["len"]
    if n < 4 * L:
        return []
    w = 2 * L + 1
    win_l = np.lib.stride_tricks.sliding_window_view(l, w)
    pl = np.zeros(n, bool)
    ctr = slice(L, n - L)
    pl[ctr] = (l[ctr] < win_l[:, :L].min(1)) & (l[ctr] <= win_l[:, L + 1:].min(1))
    zones, sw = [], None
    for i in range(L, n):
        p = i - L
        if p >= L and pl[p]:
            sw = [p, l[p], False]
        if a[i] != a[i]:
            continue
        if sw is not None and not sw[2] and c[i] < sw[1]:
            sw[2] = True
            m = sw[0] + int(np.argmax(h[sw[0]:i + 1]))
            if h[m] - c[i] >= OBP["disp"] * a[i]:
                k = m
                while k > max(0, m - 2 * L) and not (c[k] > o[k]):
                    k -= 1
                if not (c[k] > o[k]):
                    k = m
                zones.append((i, float(h[k]), float(l[k])))
    return zones


def ob_short_trades(d, a, hold):
    """Cermin ob_trades untuk short: sentuhan pertama zona jual yang candle-nya tidak tutup di atas zona.
    Masuk di open berikutnya, stop loss 0,1 ATR di atas zona, target 2 kali risiko."""
    import heapq
    zones = bear_ob_zones(d, a)
    h, o, c = d["h"], d["o"], d["c"]
    n = len(c)
    heap, zi, out, busy_until = [], 0, [], -1
    for i in range(n):
        touched = []
        while heap and heap[0][0] <= h[i]:
            bot, top, at = heapq.heappop(heap)
            touched.append((top, bot))
        while zi < len(zones) and zones[zi][0] <= i:
            at, top, bot = zones[zi]
            heapq.heappush(heap, (bot, top, at))
            zi += 1
        live = [(top, bot) for top, bot in touched if c[i] <= top]
        if not live or i <= busy_until or i + 1 >= n or a[i] != a[i]:
            continue
        top, bot = min(live)
        px = round(float(o[i + 1]), 2)
        sl = top + OB_RULE["buf"] * a[i]
        if px >= sl:
            continue
        tp = px - OB_RULE["rr"] * (sl - px)
        st, j, xp = follow_short(d, i + 1, px, tp, sl, i + hold, True)
        out.append((i, top, bot, px, tp, sl, st, j, xp))
        if j is None:
            break
        busy_until = j
    return out


def follow_short(d, e, px, tp, sl, last, gap_ok):
    """Ikuti posisi short dari candle e; stop loss dicek lebih dulu."""
    n = len(d["c"])
    for j in range(e, min(last, n - 1) + 1):
        if d["h"][j] >= sl:
            xp = d["o"][j] if gap_ok and j > e and d["o"][j] > sl else sl
            return "SL", j, xp
        if d["l"][j] <= tp:
            return "TP", j, tp
    if last <= n - 1:
        return "waktu", last, d["c"][last]
    return "terbuka", None, None


def ema(x, p):
    """EMA dengan awal rata-rata sederhana, sama dengan ema() di index.html."""
    import numpy as np
    o = np.full(len(x), np.nan)
    if len(x) < p:
        return o
    o[p - 1] = x[:p].mean()
    k = 2 / (p + 1)
    for i in range(p, len(x)):
        o[i] = x[i] * k + o[i - 1] * (1 - k)
    return o


def fib_legs(d, a):
    """Swing Fibonacci di setiap candle, salinan fibOf() di index.html (dihitung bertahap).
    Mengembalikan generator (i, up, A_p, A_v, e, ev): kaki swing yang berlaku saat candle i tutup, atau None."""
    import numpy as np
    h, l, c = d["h"], d["l"], d["c"]
    n, L, K = len(c), FIB["len"], FIB["k"]
    w = 2 * L + 1
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    if n >= w:
        wh = np.lib.stride_tricks.sliding_window_view(h, w)
        wl = np.lib.stride_tricks.sliding_window_view(l, w)
        ctr = slice(L, n - L)
        ph[ctr] = (h[ctr] > wh[:, :L].max(1)) & (h[ctr] >= wh[:, L + 1:].max(1))
        pl[ctr] = (l[ctr] < wl[:, :L].min(1)) & (l[ctr] <= wl[:, L + 1:].min(1))
    e50 = ema(c, 50)
    Z = []                                   # [jenis, indeks, nilai]

    def add(t, p, v):
        if not Z:
            Z.append([t, p, v]); return True
        z = Z[-1]
        if z[0] == t:
            if (v > z[2]) if t == "H" else (v < z[2]):
                z[1], z[2] = p, v; return True
            return False
        if abs(v - z[2]) >= K * a[p]:        # NaN -> False, sama dengan JS
            Z.append([t, p, v]); return True
        return False

    ext = None                               # [e, ev, ekstrem berlawanan sejak B]
    for i in range(n):
        p = i - L
        changed = False
        if p >= L:
            if ph[p]:
                changed |= add("H", p, h[p])
            if pl[p]:
                changed |= add("L", p, l[p])
        if len(Z) < 2:
            yield i, None
            continue
        A, B = Z[-2], Z[-1]
        up = B[0] == "H"
        if changed or ext is None:
            seg_h, seg_l = h[B[1] + 1:i + 1], l[B[1] + 1:i + 1]
            if up:
                e, ev = B[1], B[2]
                if len(seg_h) and seg_h.max() > ev:
                    e, ev = B[1] + 1 + int(seg_h.argmax()), float(seg_h.max())
                opp = seg_l.min() if len(seg_l) else np.inf
            else:
                e, ev = B[1], B[2]
                if len(seg_l) and seg_l.min() < ev:
                    e, ev = B[1] + 1 + int(seg_l.argmin()), float(seg_l.min())
                opp = seg_h.max() if len(seg_h) else -np.inf
            ext = [e, ev, opp]
        elif i > B[1]:
            if up:
                if h[i] > ext[1]:
                    ext[0], ext[1] = i, h[i]
                ext[2] = min(ext[2], l[i])
            else:
                if l[i] < ext[1]:
                    ext[0], ext[1] = i, l[i]
                ext[2] = max(ext[2], h[i])
        e, ev, opp = ext
        if (opp < A[2]) if up else (opp > A[2]):
            yield i, None; continue
        if not ((e50[e] > e50[A[1]]) if up else (e50[e] < e50[A[1]])):
            yield i, None; continue
        yield i, (up, A[1], A[2], e, ev)


def fib_trades(d, a, hold, side):
    """Fibonacci pada swing zigzag terakhir (sama dengan Fitur 3 di grafik).
    Long: tren naik, candle menyentuh level 0,62 dan tutup tidak di bawah 0,79.
    Short: tren turun, candle menyentuh 0,62 dan tutup tidak di atas 0,79.
    Masuk di open berikutnya, stop loss 0,1 ATR di luar titik 1 (awal swing), target di titik 0 (ujung swing).
    Satu transaksi per swing."""
    h, l, o, c = d["h"], d["l"], d["o"], d["c"]
    n = len(c)
    out, busy, used = [], -1, None
    for i, leg in fib_legs(d, a):
        if leg is None or i <= busy or i + 1 >= n or a[i] != a[i]:
            continue
        up, ap, av, e, ev = leg
        if up != (side == "long") or not e < i or (ap, e) == used:
            continue
        H, L = (ev, av) if up else (av, ev)
        R = H - L
        if R <= 0:
            continue
        if up:
            if not (l[i] <= H - FIB["entry"] * R and c[i] >= H - FIB["zone"] * R):
                continue
            px = round(float(o[i + 1]), 2)
            sl, tp = L - FIB["buf"] * a[i], H
            if not (sl < px < tp):
                continue
            st, j, xp = follow(d, i + 1, px, tp, sl, i + hold, True)
        else:
            if not (h[i] >= L + FIB["entry"] * R and c[i] <= L + FIB["zone"] * R):
                continue
            px = round(float(o[i + 1]), 2)
            sl, tp = H + FIB["buf"] * a[i], L
            if not (tp < px < sl):
                continue
            st, j, xp = follow_short(d, i + 1, px, tp, sl, i + hold, True)
        used = (ap, e)
        out.append((i, float(H), float(L), px, tp, sl, st, j, xp))
        if j is None:
            break
        busy = j
    return out


def ret_of(side, px, xp):
    return xp / px - 1 - 2 * FEE if side == "long" else (px - xp) / px - 2 * FEE_SHORT


def score_short_trades(d, a, sc, hold):
    """Short saat skor turun ke <= 35. Masuk di open berikutnya, stop loss dan target 1,5 ATR."""
    o, c = d["o"], d["c"]
    n, out, i = len(c), [], 1
    while i < n:
        if not (sc[i] <= LO and not (sc[i - 1] <= LO)) or a[i] != a[i]:
            i += 1
            continue
        e = i + 1
        if e >= n:
            out.append((i, None, None, None, "menunggu masuk", None, None))
            break
        px = round(float(o[e]), 2)
        tp, sl = px - 1.5 * a[i], px + 1.5 * a[i]
        st, j, xp = follow_short(d, e, px, tp, sl, e + hold - 1, True)
        out.append((i, px, tp, sl, st, j, xp))
        if j is None:
            break
        i = j + 1
    return out


def follow(d, e, px, tp, sl, last, gap_ok):
    """Ikuti posisi long dari candle e. Mengembalikan (status, indeks keluar, harga keluar)."""
    n = len(d["c"])
    for j in range(e, min(last, n - 1) + 1):
        if d["l"][j] <= sl:
            xp = d["o"][j] if gap_ok and j > e and d["o"][j] < sl else sl
            return "SL", j, xp
        if d["h"][j] >= tp:
            return "TP", j, tp
    if last <= n - 1:
        return "waktu", last, d["c"][last]
    return "terbuka", None, None


def squeeze_mom(d, n=20, k=1.5):
    """Squeeze Momentum LazyBear, sama dengan squeezeOf() di index.html. Mengembalikan (squeeze aktif, momentum)."""
    h, l, c = d["h"], d["l"], d["c"]
    N = len(c)
    win = lambda x: np.lib.stride_tricks.sliding_window_view(x, n)
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    on, y, v = np.zeros(N, bool), np.full(N, np.nan), np.full(N, np.nan)
    m = win(c).mean(1)
    on[n - 1:] = k * win(c).std(1) < k * win(tr).mean(1)
    y[n - 1:] = c[n - 1:] - ((win(h).max(1) + win(l).min(1)) / 2 + m) / 2
    x = np.arange(n) - (n - 1) / 2
    v[n - 1:] = win(y) @ (1 / n + x * ((n - 1) / 2) / (x * x).sum())
    return on, v


def stoch_rsi(c, p=14):
    """Stoch RSI (14, 14, 3, 3), sama dengan stochOf() di index.html. Mengembalikan (K, D)."""
    n = len(c)
    r, S = np.full(n, 50.0), np.full(n, np.nan)
    u = w = 0.0
    for i in range(1, n):
        q = c[i] - c[i - 1]
        u += (max(q, 0.0) - u) / p
        w += (max(-q, 0.0) - w) / p
        r[i] = 100 * u / (u + w) if u + w > 0 else 50.0
    for i in range(2 * p, n):
        lo, hi = r[i - p + 1:i + 1].min(), r[i - p + 1:i + 1].max()
        S[i] = 100 * (r[i] - lo) / (hi - lo) if hi > lo else 50.0
    avg3 = lambda x: np.round((np.r_[np.nan, np.nan, x[:-2]] + np.r_[np.nan, x[:-1]] + x) / 3, 6)
    K = avg3(S)
    return K, avg3(K)


def signal_rules(d):
    """Fitur 4, 5, 6: (kunci, nama, masuk long, keluar long, masuk short, keluar short, stop loss dalam ATR)."""
    c = d["c"]
    on, v = squeeze_mom(d)
    K, D = stoch_rsi(c)
    e = ema(c, 100)
    pv = lambda x: np.r_[np.nan, x[:-1]]
    with np.errstate(invalid="ignore"):
        up, dn = v > pv(v), v < pv(v)
        rel = ~on & np.r_[False, on[:-1]]
        buy = (pv(K) <= pv(D)) & (K > D) & (K < 20)
        sell = (pv(K) >= pv(D)) & (K < D) & (K > 80)
        return [("sqz", "Squeeze Momentum", rel & up & (v > 0) & (c > e) & (c > pv(c)), dn,
                 rel & dn & (v < 0) & (c < e) & (c < pv(c)), up, 0),
                ("stoch", "Stoch RSI", buy, sell, sell, buy, 0),
                ("kombi", "Kombinasi 4 dan 5", buy & (v > 0) & (c > e), sell, sell & (v < 0) & (c < e), buy, 1.5)]


def signal_trades(d, a, en, ex, side, slk):
    """Satu posisi: masuk di open sesudah `en`, keluar di open sesudah `ex` atau kena stop loss slk x ATR (dicek lebih dulu).
    Mengembalikan daftar (i_sinyal, entry, sl, status, waktu_keluar_i, harga_keluar)."""
    o, h, l = d["o"], d["h"], d["l"]
    n, s, out, free = len(o), 1 if side == "long" else -1, [], 0
    for i in np.flatnonzero(en):
        if i < free or not a[i] > 0:
            continue
        if i + 1 >= n:
            out.append((i, None, None, "menunggu masuk", None, None))
            break
        px = round(float(o[i + 1]), 2)
        sl = float(o[i + 1]) - s * slk * a[i] if slk else None
        st, j, xp = "terbuka", None, None
        for q in range(i + 1, n):
            if slk and (l[q] <= sl if s > 0 else h[q] >= sl):
                gap = q > i + 1 and (o[q] < sl if s > 0 else o[q] > sl)
                st, j, xp, free = "SL", q, o[q] if gap else sl, q + 1
                break
            if ex[q]:
                if q + 1 < n:
                    st, j, xp, free = "sinyal", q, o[q + 1], q
                break
        out.append((i, px, sl, st, j, xp))
        if j is None:
            break
    return out


def journal_for(d, sym, iv, start_ms):
    ms, hold, name = TFS[iv]
    t, o, c = d["t"], d["o"], d["c"]
    n = len(c)
    a = atr_series(d["h"], d["l"], c)
    out = []
    # skor dashboard
    sc = score_series(c)
    i = 1
    while i < n:
        if not (sc[i] >= HI and not (sc[i - 1] >= HI)) or a[i] != a[i] or t[i] + ms < start_ms:
            i += 1
            continue
        rec = dict(id=f"skor-{sym}-{iv}-{int(t[i])}", rule="Skor dashboard", side="long", sym=sym[:3], tf=iv, tf_name=name,
                   signal_t=int(t[i] + ms), score=round(float(sc[i]), 1))
        e = i + 1
        if e >= n:
            rec.update(status="menunggu masuk")
            out.append(rec)
            break
        px = round(float(o[e]), 2)
        tp, sl = px + 1.5 * a[i], px - 1.5 * a[i]
        last = e + hold - 1
        st, j, xp = follow(d, e, px, tp, sl, last, True)
        rec.update(entry=px, tp=round(tp, 2), sl=round(sl, 2), until_t=int(t[e] + hold * ms), status=st)
        if j is not None:
            rec.update(exit_t=int(t[j] + ms), exit=round(float(xp), 2), ret=round(float(xp / px - 1 - 2 * FEE), 6))
            out.append(rec)
            i = j + 1
        else:
            rec["last"] = round(float(c[-1]), 2)
            rec["ret_now"] = round(float(c[-1] / px - 1 - 2 * FEE), 6)
            out.append(rec)
            break
    # CCI 5 menit
    if iv == "5m":
        cc = cci_series(d["h"], d["l"], c, CCI["n"])
        i = 1
        while i < n:
            if not (cc[i - 1] <= CCI["th"] < cc[i]) or a[i] != a[i] or a[i] / c[i] < CCI["gate"] or t[i] + ms < start_ms:
                i += 1
                continue
            px = round(float(c[i]), 2)
            tp, sl = px + CCI["tp"] * a[i], px - CCI["sl"] * a[i]
            rec = dict(id=f"cci-{sym}-{int(t[i])}", rule="CCI 5 menit (riset)", side="long", sym=sym[:3], tf=iv, tf_name=name,
                       signal_t=int(t[i] + ms), entry=px, tp=round(tp, 2), sl=round(sl, 2),
                       until_t=int(t[i] + ms + CCI["hold"] * ms))
            st, j, xp = follow(d, i + 1, px, tp, sl, i + CCI["hold"], False)
            rec["status"] = st
            if j is not None:
                rec.update(exit_t=int(t[j] + ms), exit=round(float(xp), 2), ret=round(float(xp / px - 1 - 2 * FEE), 6))
                out.append(rec)
                i = j + 1
            else:
                rec["last"] = round(float(c[-1]), 2)
                rec["ret_now"] = round(float(c[-1] / px - 1 - 2 * FEE), 6)
                out.append(rec)
                break
    # Short: skor dashboard dan Order Block jual
    for i, px, tp, sl, st, j, xp in score_short_trades(d, a, sc, hold):
        if t[i] + ms < start_ms:
            continue
        rec = dict(id=f"skor-s-{sym}-{iv}-{int(t[i])}", rule="Skor dashboard", side="short", sym=sym[:3], tf=iv,
                   tf_name=name, signal_t=int(t[i] + ms), score=round(float(sc[i]), 1), status=st)
        if px is not None:
            rec.update(entry=px, tp=round(tp, 2), sl=round(sl, 2), until_t=int(t[i] + ms + hold * ms))
        if j is not None:
            rec.update(exit_t=int(t[j] + ms), exit=round(float(xp), 2), ret=round(float(ret_of("short", px, xp)), 6))
        elif px is not None:
            rec["last"] = round(float(c[-1]), 2)
            rec["ret_now"] = round(float(ret_of("short", px, c[-1])), 6)
        out.append(rec)
    for i, top, bot, px, tp, sl, st, j, xp in ob_short_trades(d, a, hold):
        if t[i] + ms < start_ms:
            continue
        rec = dict(id=f"ob-s-{sym}-{iv}-{int(t[i])}", rule="Order Block ekstrem", side="short", sym=sym[:3], tf=iv,
                   tf_name=name, signal_t=int(t[i] + ms), zone=[round(bot, 2), round(top, 2)], entry=px,
                   tp=round(tp, 2), sl=round(sl, 2), until_t=int(t[i] + ms + hold * ms), status=st)
        if j is not None:
            rec.update(exit_t=int(t[j] + ms), exit=round(float(xp), 2), ret=round(float(ret_of("short", px, xp)), 6))
        else:
            rec["last"] = round(float(c[-1]), 2)
            rec["ret_now"] = round(float(ret_of("short", px, c[-1])), 6)
        out.append(rec)
    # Fibonacci (long dan short)
    for side in ("long", "short"):
        for i, H, L, px, tp, sl, st, j, xp in fib_trades(d, a, hold, side):
            if t[i] + ms < start_ms:
                continue
            rec = dict(id=f"fib-{side[0]}-{sym}-{iv}-{int(t[i])}", rule="Fibonacci", side=side, sym=sym[:3], tf=iv,
                       tf_name=name, signal_t=int(t[i] + ms), swing=[round(L, 2), round(H, 2)], entry=px,
                       tp=round(tp, 2), sl=round(sl, 2), until_t=int(t[i] + ms + hold * ms), status=st)
            if j is not None:
                rec.update(exit_t=int(t[j] + ms), exit=round(float(xp), 2), ret=round(float(ret_of(side, px, xp)), 6))
            else:
                rec["last"] = round(float(c[-1]), 2)
                rec["ret_now"] = round(float(ret_of(side, px, c[-1])), 6)
            out.append(rec)
    # Fitur 4, 5, 6: Squeeze Momentum, Stoch RSI dan kombinasinya
    for key, rule, el, xl, es, xs, slk in signal_rules(d):
        for side, en, ex in (("long", el, xl), ("short", es, xs)):
            for i, px, sl, st, j, xp in signal_trades(d, a, en, ex, side, slk):
                if t[i] + ms < start_ms:
                    continue
                rec = dict(id=f"{key}-{side[0]}-{sym}-{iv}-{int(t[i])}", rule=rule, side=side, sym=sym[:3], tf=iv,
                           tf_name=name, signal_t=int(t[i] + ms), status=st)
                if px is not None:
                    rec["entry"] = px
                if sl is not None:
                    rec["sl"] = round(float(sl), 2)
                if j is not None:
                    rec.update(exit_t=int(t[j] + ms), exit=round(float(xp), 2), ret=round(float(ret_of(side, px, xp)), 6))
                elif px is not None:
                    rec["last"] = round(float(c[-1]), 2)
                    rec["ret_now"] = round(float(ret_of(side, px, c[-1])), 6)
                out.append(rec)
    # Extreme Order Block (beli)
    for i, top, bot, px, tp, sl, st, j, xp in ob_trades(d, a, hold):
        if t[i] + ms < start_ms:
            continue
        rec = dict(id=f"ob-{sym}-{iv}-{int(t[i])}", rule="Order Block ekstrem", side="long", sym=sym[:3], tf=iv, tf_name=name,
                   signal_t=int(t[i] + ms), zone=[round(bot, 2), round(top, 2)], entry=px, tp=round(tp, 2),
                   sl=round(sl, 2), until_t=int(t[i] + ms + hold * ms), status=st)
        if j is not None:
            rec.update(exit_t=int(t[j] + ms), exit=round(float(xp), 2), ret=round(float(xp / px - 1 - 2 * FEE), 6))
        else:
            rec["last"] = round(float(c[-1]), 2)
            rec["ret_now"] = round(float(c[-1] / px - 1 - 2 * FEE), 6)
        out.append(rec)
    return out


def summarize(trades):
    groups = {}
    for r in trades:
        k = f'{r["rule"]}|{r["sym"]}|{r["tf"]}|{r.get("side", "long")}'
        groups.setdefault(k, []).append(r)
    rows = []
    order = list(TFS)
    rules = ["Skor dashboard", "Order Block ekstrem", "Fibonacci", "Squeeze Momentum", "Stoch RSI",
             "Kombinasi 4 dan 5", "CCI 5 menit (riset)"]
    key = lambda k: (rules.index(k.split("|")[0]) if k.split("|")[0] in rules else 9, k.split("|")[3] != "long",
                     k.split("|")[1], order.index(k.split("|")[2]))
    for k, rs in sorted(groups.items(), key=lambda kv: key(kv[0])):
        done = [r["ret"] for r in rs if "ret" in r]
        rows.append(dict(rule=rs[0]["rule"], side=rs[0].get("side", "long"), sym=rs[0]["sym"], tf=rs[0]["tf"], tf_name=rs[0]["tf_name"],
                         signals=len(rs), closed=len(done), open=sum(1 for r in rs if r["status"] == "terbuka"),
                         win=round(sum(x > 0 for x in done) / len(done), 4) if done else None,
                         avg=round(sum(done) / len(done), 6) if done else None,
                         total=round(float(np.prod([1 + x for x in done]) - 1), 6) if done else None))
    return rows


def fmt_p(x):
    return f"${x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_t(ms):
    return time.strftime("%d %b %H.%M WIB", time.gmtime(ms / 1000 + 7 * 3600))


def notify(trades, prev, now):
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        return
    old = {r["id"]: r for r in (prev or {}).get("trades", [])}
    msgs = []
    for r in trades:
        o = old.get(r["id"])
        fresh = prev is not None or now - r["signal_t"] < 2 * 3600e3
        if o is None and fresh and r["status"] in ("terbuka", "menunggu masuk"):
            lv = "\nMasuk " + " · ".join(f"{k}{fmt_p(r[x])}" for k, x in (("", "entry"), ("target ", "tp"), ("stop loss ", "sl")) if x in r) if "entry" in r else "\nHarga masuk menunggu candle berikutnya."
            msgs.append(f'{"LONG" if r.get("side", "long") == "long" else "SHORT"} {r["sym"]} {r["tf_name"]} ({r["rule"]})\nSinyal {fmt_t(r["signal_t"])}{lv}')
        elif "ret" in r and (o is None or "ret" not in o) and (prev is not None):
            how = {"TP": "kena target", "SL": "kena stop loss", "waktu": "ditutup karena batas waktu", "sinyal": "keluar karena sinyal"}[r["status"]]
            pr = f"{r['ret'] * 100:+.2f}".replace(".", ",")
            msgs.append(f'SELESAI {r.get("side", "long").upper()} {r["sym"]} {r["tf_name"]} ({r["rule"]}): {how}, hasil {pr}% setelah biaya')
    for m in msgs[:20]:
        body = urllib.parse.urlencode({"chat_id": chat, "text": "Radar Kripto · " + m}).encode()
        try:
            urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage", body, timeout=20).read()
        except Exception as e:
            print("Telegram gagal:", e)
    print(f"notifikasi: {len(msgs)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="_site/data")
    ap.add_argument("--prev-url")
    ap.add_argument("--start", default=START)
    a = ap.parse_args()
    start_ms = ms_of(a.start)
    now = int(time.time() * 1000)
    trades = []
    for sym in SYMBOLS:
        for iv in TFS:
            d = load(a.data, sym, iv, start_ms)
            if d is not None and len(d["c"]) > 260:
                trades += journal_for(d, sym, iv, start_ms)
    trades.sort(key=lambda r: r["signal_t"], reverse=True)
    out = dict(version=2, generated=now, start=a.start, fee=FEE, fee_short=FEE_SHORT, hi=HI, lo=LO, trades=trades, summary=summarize(trades))
    prev = None
    if a.prev_url:
        try:
            with urllib.request.urlopen(a.prev_url, timeout=30) as f:
                prev = json.load(f)
        except Exception as e:
            print("Jurnal lama tidak terbaca:", e)
    notify(trades, prev, now)
    with open(os.path.join(a.data, "journal.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    with open(os.path.join(a.data, "journal.csv"), "w", newline="") as f:
        cols = ["id", "rule", "side", "sym", "tf", "signal_t", "score", "entry", "tp", "sl", "until_t", "status", "exit_t", "exit", "ret", "ret_now"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(trades)
    print(f"jurnal: {len(trades)} sinyal sejak {a.start}")


if __name__ == "__main__":
    main()
