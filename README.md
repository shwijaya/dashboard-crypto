# Radar Kripto: BTC & ETH

Dashboard analisis teknikal untuk BTC dan ETH pada lima timeframe (5 menit, 15 menit, 1 jam, 4 jam, 1 hari). Dashboard menghitung skor 0 sampai 100 dari empat indikator (tren EMA, RSI, MACD, Bollinger Bands), memberi sinyal beli, tahan, atau jual, menampilkan harga beli, stop loss, dan target, serta menguji seberapa sering sinyal itu benar di masa lalu.

Dashboard ini alat bantu belajar membaca grafik, bukan saran investasi.

## Cara kerja

```
Binance (arsip bulanan + API)
        │  tiap jam, GitHub Actions
        ▼
scripts/update_data.py  ──►  data/<SIMBOL>/<timeframe>/<YYYY-MM>.csv.gz
                              data/manifest.json
        │  diterbitkan bersama index.html
        ▼
GitHub Pages  ──►  browser: baca CSV, tambal candle terbaru dari Binance,
                   simpan riwayat di IndexedDB
```

- **Riwayat sejak Agustus 2017** diambil dari arsip bulanan resmi Binance (data.binance.vision). Bulan berjalan diambil dari API klines.
- **File data** berupa CSV terkompresi gzip, satu file per bulan, dengan kolom `t,o,h,l,c,v`. Kolom `t` adalah waktu buka candle dalam milidetik UTC.
- **Data tidak di-commit ke repositori.** Setiap run, skrip mengunduh data yang sudah terbit di situs, menambah candle baru, lalu menerbitkan ulang. Dengan begitu riwayat git tetap kecil.
- **Browser** mengunduh bulan terbaru dulu supaya dashboard cepat tampil, lalu sisanya di belakang layar. Pada kunjungan berikutnya, browser hanya mengunduh file bulan yang berubah.

## Menjalankan skrip secara lokal

Skrip hanya memakai pustaka bawaan Python 3.9 ke atas.

```bash
python scripts/update_data.py --out data
# atau mulai dari data yang sudah terbit:
python scripts/update_data.py --out data --seed-url https://shwijaya.github.io/dashboard-crypto/data
```

Untuk mencoba dashboard dengan data lokal, sajikan folder lewat server http (CSV tidak bisa dibaca dari `file://`):

```bash
python -m http.server 8000
# lalu buka http://localhost:8000
```

Kalau `index.html` dibuka langsung dari komputer, dashboard otomatis mengambil data langsung dari Binance.

## Membaca file CSV

```bash
zcat data/ETHUSDT/15m/2026-12.csv.gz | head
```

Di Excel atau LibreOffice, ekstrak dulu file `.csv.gz` (misalnya dengan 7-Zip), lalu buka file `.csv`-nya.

## Jadwal

Workflow `.github/workflows/update-data.yml` berjalan setiap jam pada menit ke-17 (UTC), setiap ada push ke `main`, dan bisa dijalankan manual dari tab Actions.

## Login

Dashboard menampilkan layar login sebelum memuat data. Akun disimpan di `window.RK_USERS` (bagian `<head>` di `index.html`) sebagai salt dan hash PBKDF2-SHA256, bukan password. Tambah akun dengan `python scripts/make_login.py nama@contoh.com`, lalu tempel barisnya ke `RK_USERS`.

Catatan: ini gerbang di sisi browser. Kode halaman dan file CSV di `data/` tetap publik di GitHub Pages, jadi login ini mencegah orang awam membuka dashboard, bukan pengamanan data.

## Jurnal paper trading

`scripts/journal.py` berjalan di workflow `update-data.yml` setiap jam, setelah data diperbarui. Skrip ini menghitung ulang
sinyal BELI dari candle yang sudah tutup (skor dashboard untuk BTC dan ETH di 5 menit sampai 1 hari, plus CCI 5 menit hasil riset),
mengikuti setiap posisi sampai target, stop loss atau batas waktu, lalu menulis `data/journal.json` dan `data/journal.csv` ke situs.
Hasil dihitung setelah biaya 0,075% per sisi. Jurnal mulai 16 Desember 2026 dan aturannya tidak diubah selama berjalan.

Notifikasi Telegram bersifat opsional. Tambahkan secret `TELEGRAM_BOT_TOKEN` dan `TELEGRAM_CHAT_ID` di
Settings → Secrets and variables → Actions. Tanpa secret itu, jurnal tetap dibuat dan notifikasi dilewati.

Catatan: repo dan situs bersifat publik, jadi file jurnal juga bisa dibaca siapa pun yang tahu alamatnya.

Sejak 1 Januari 2027 jurnal juga mencatat Squeeze Momentum, Stoch RSI, dan kombinasinya (Fitur 4, 5, 6 di grafik), long dan short.
Ketiganya keluar posisi berdasarkan sinyal, bukan target harga, dan dihitung sejak awal jurnal.
