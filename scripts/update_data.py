#!/usr/bin/env python3
"""Pembaru data candle BTC dan ETH untuk dashboard Radar Kripto.

Data disimpan per bulan sebagai CSV terkompresi gzip:
    <out>/<SYMBOL>/<interval>/<YYYY-MM>.csv.gz
dengan kolom t,o,h,l,c,v (t = waktu buka candle dalam milidetik UTC).
Ringkasan semua file ada di <out>/manifest.json.

Sumber data:
  * bulan yang sudah lewat: arsip bulanan resmi Binance (data.binance.vision);
  * bulan berjalan, atau bulan yang arsipnya belum terbit: API klines Binance.

Kalau folder <out> kosong dan --seed-url diberikan, skrip lebih dulu mengunduh
data yang sudah terbit di situs (GitHub Pages), lalu hanya menambah candle baru.

Hanya memakai pustaka bawaan Python 3.9+.
"""
import argparse
import datetime as dt
import gzip
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

SYMBOLS = ["BTCUSDT", "ETHUSDT"]
INTERVALS = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
API_HOSTS = os.environ.get(
    "BINANCE_API_HOSTS",
    "https://data-api.binance.vision,https://api.binance.com,https://api1.binance.com,https://api2.binance.com",
).split(",")
ARCHIVE = os.environ.get("BINANCE_ARCHIVE", "https://data.binance.vision")
UA = {"User-Agent": "radar-kripto-updater/1.0"}
HEADER = "t,o,h,l,c,v\n"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def http_get(url, timeout=60, tries=4):
    """Unduh URL. Mengembalikan bytes, atau None kalau 404."""
    for att in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (418, 429):
                wait = int(e.headers.get("Retry-After") or 30)
                log(f"  dibatasi Binance (HTTP {e.code}), menunggu {wait} detik")
                time.sleep(wait)
                continue
            if att == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if att == tries - 1:
                raise
        time.sleep(2 * (att + 1))
    raise RuntimeError(f"gagal mengunduh {url}")


def api(path):
    """Panggil API Binance, mencoba beberapa host secara bergantian."""
    err = None
    for host in API_HOSTS:
        try:
            body = http_get(host.rstrip("/") + path, timeout=30, tries=2)
            if body is not None:
                return json.loads(body)
        except Exception as e:  # coba host berikutnya
            err = e
    raise RuntimeError(f"semua host API gagal untuk {path}: {err}")


def month_of(ms):
    d = dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc)
    return f"{d.year:04d}-{d.month:02d}"


def month_start(m):
    y, mo = map(int, m.split("-"))
    return int(dt.datetime(y, mo, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)


def next_month(m):
    y, mo = map(int, m.split("-"))
    return f"{y + (mo == 12):04d}-{mo % 12 + 1:02d}"


def months_between(a, b):
    out, m = [], a
    while m <= b:
        out.append(m)
        m = next_month(m)
    return out


def num(s):
    """Rapikan angka dari Binance: '90123.45000000' menjadi '90123.45'."""
    s = str(s)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def norm_row(r):
    t = int(float(r[0]))
    if t > 10**14:  # arsip sejak 2025 memakai mikrodetik
        t //= 1000
    return [t, num(r[1]), num(r[2]), num(r[3]), num(r[4]), num(r[5])]


def read_month(path):
    rows = []
    with gzip.open(path, "rt") as f:
        next(f, None)
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) >= 6:
                rows.append([int(p[0])] + p[1:6])
    return rows


def write_month(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    buf = io.StringIO()
    buf.write(HEADER)
    for r in rows:
        buf.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]}\n")
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0, compresslevel=9) as gz:
            gz.write(buf.getvalue().encode())
    os.replace(tmp, path)


def from_archive(sym, iv, m):
    url = f"{ARCHIVE}/data/spot/monthly/klines/{sym}/{iv}/{sym}-{iv}-{m}.zip"
    body = http_get(url, timeout=120)
    if body is None:
        return None
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        text = z.read(z.namelist()[0]).decode()
    rows = []
    for line in text.splitlines():
        p = line.split(",")
        if len(p) < 6 or not p[0].strip().isdigit():
            continue  # lewati baris judul
        rows.append(norm_row(p))
    return rows


def from_api(sym, iv, start, end, now):
    """Candle yang sudah tutup dengan waktu buka di [start, end)."""
    ms, rows, t = INTERVALS[iv], [], start
    while t < end:
        part = api(f"/api/v3/klines?symbol={sym}&interval={iv}&startTime={t}&endTime={end - 1}&limit=1000")
        if not part:
            break
        for k in part:
            if int(k[6]) < now:
                rows.append(norm_row(k))
        t = int(part[-1][0]) + ms
        if len(part) < 1000:
            break
    return rows


def merge(old, new):
    d = {r[0]: r for r in old}
    for r in new:
        d[r[0]] = r
    return [d[k] for k in sorted(d)]


def seed_from_site(out, seed_url, workers):
    """Unduh data yang sudah terbit (dipakai saat folder data masih kosong)."""
    body = http_get(seed_url.rstrip("/") + "/manifest.json", timeout=60, tries=2)
    if not body:
        log("Belum ada data di situs, mulai dari arsip Binance.")
        return None
    man = json.loads(body)
    jobs = []
    for sym, ivs in man.get("symbols", {}).items():
        for iv, info in ivs.items():
            for m, n, _last in info.get("months", []):
                jobs.append((sym, iv, m))

    def get(job):
        sym, iv, m = job
        path = os.path.join(out, sym, iv, f"{m}.csv.gz")
        if os.path.exists(path):
            return
        b = http_get(f"{seed_url.rstrip('/')}/{sym}/{iv}/{m}.csv.gz", timeout=60)
        if b:
            gzip.decompress(b)  # pastikan file utuh
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(b)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(get, jobs))
    log(f"Seed dari situs: {len(jobs)} file.")
    return man


def update_series(out, sym, iv, prev, now, workers):
    ms = INTERVALS[iv]
    base = os.path.join(out, sym, iv)
    first = prev.get("first") if prev else None
    if not first:
        k = api(f"/api/v3/klines?symbol={sym}&interval={iv}&startTime=0&limit=1")
        first = int(k[0][0])
    cur = month_of(now)
    months = months_between(month_of(first), cur)
    meta = {m: (n, last) for m, n, last in (prev or {}).get("months", [])}
    touched = 0

    def final(m, last):
        return m < cur and last is not None and last >= month_start(next_month(m)) - ms

    def work(m):
        path = os.path.join(base, f"{m}.csv.gz")
        have = os.path.exists(path)
        n, last = meta.get(m, (None, None))
        if have and last is None:
            rows = read_month(path)
            n, last = len(rows), (rows[-1][0] if rows else None)
        if have and final(m, last):
            return m, n, last, False
        end = min(month_start(next_month(m)), now)
        if not have and m < cur:
            rows = from_archive(sym, iv, m)
            if rows is None:
                rows = from_api(sym, iv, max(month_start(m), first), end, now)
            else:
                # arsip kadang belum lengkap: lengkapi ujungnya lewat API
                tail_from = (rows[-1][0] + ms) if rows else month_start(m)
                if tail_from < end:
                    rows = merge(rows, from_api(sym, iv, tail_from, end, now))
        else:
            rows = read_month(path) if have else []
            start = (rows[-1][0] + ms) if rows else max(month_start(m), first)
            if start < end:
                rows = merge(rows, from_api(sym, iv, start, end, now))
        rows = [r for r in rows if month_of(r[0]) == m]
        if not rows:
            return m, 0, None, False
        write_month(path, rows)
        return m, len(rows), rows[-1][0], True

    past = [m for m in months if m < cur]
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(work, past))
    results.append(work(cur))
    out_months = []
    for m, n, last, t in results:
        touched += t
        if n:
            out_months.append([m, n, last])
    rows = sum(n for _, n, _ in out_months)
    info = {
        "first": first,
        "last": out_months[-1][2] if out_months else None,
        "rows": rows,
        "months": out_months,
    }
    expected = (info["last"] - first) // ms + 1 if info["last"] else 0
    log(f"{sym} {iv}: {rows:,} candle dalam {len(out_months)} bulan, {touched} file diperbarui"
        + (f", {expected - rows:,} candle kosong di sumber" if expected > rows else ""))
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data", help="folder data (default: data)")
    ap.add_argument("--seed-url", help="alamat folder data di situs yang sudah terbit")
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--intervals", default=",".join(INTERVALS))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    man_path = os.path.join(a.out, "manifest.json")
    prev = None
    if os.path.exists(man_path):
        with open(man_path) as f:
            prev = json.load(f)
    elif a.seed_url:
        try:
            prev = seed_from_site(a.out, a.seed_url, a.workers)
        except Exception as e:
            log(f"Seed dari situs gagal ({e}), mulai dari arsip Binance.")
    now = int(time.time() * 1000)
    man = {"version": 1, "updated": now, "columns": ["t", "o", "h", "l", "c", "v"],
           "intervals": INTERVALS, "symbols": {}}
    t0 = time.time()
    for sym in a.symbols.split(","):
        man["symbols"][sym] = {}
        for iv in a.intervals.split(","):
            p = ((prev or {}).get("symbols", {}).get(sym, {}).get(iv)) or None
            man["symbols"][sym][iv] = update_series(a.out, sym, iv, p, now, a.workers)
    with open(man_path + ".tmp", "w") as f:
        json.dump(man, f, separators=(",", ":"))
    os.replace(man_path + ".tmp", man_path)
    log(f"Selesai dalam {time.time() - t0:.0f} detik.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"GAGAL: {e}")
        sys.exit(1)
