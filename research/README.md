# Riset scalping ETH 5 dan 15 menit

Optimasi parameter dan komposisi skor komposit (Tren, RSI, MACD, Bollinger) dashboard Radar Kripto,
dengan backtest out-of-sample dan biaya transaksi Binance. Laporan lengkap ada di dokumen
"Optimasi parameter indikator teknikal untuk scalping ETH 5 dan 15 menit".

## Isi folder

| Folder | Isi |
|---|---|
| `data/ETHUSDT/<tf>/<YYYY-MM>.csv.gz` | Candle ETH/USDT spot Binance 5m, 15m, 1h, 4h sejak 17 Agustus 2017 (kolom `t,o,h,l,c,v`, `t` = waktu buka dalam ms UTC) |
| `code/core.py` | Pemuatan data, indikator (numba), skor komposit, simulator transaksi, metrik |
| `code/s0_baseline.py` | Baseline aturan dashboard (skor ≥65, TP/SL 1,5 ATR) |
| `code/s1_explore.py` | Autokorelasi return, ATR relatif, IC Spearman tiap komponen |
| `code/s2_optimize.py` | Optimasi Optuna TPE per timeframe dan tujuan (`win80` atau `sharpe`) |
| `code/s3_evaluate.py` | Evaluasi E1 di data uji, sensitivitas biaya, per tahun, Deflated Sharpe Ratio |
| `code/s4_candidates.py` | Uji data uji untuk kandidat E2 sampai E4 |
| `code/s5_robust.py` | Uji ketahanan kandidat terbaik (bootstrap, DSR, per tahun, sensitivitas parameter) |
| `code/s6_figs.py` | Gambar ringkasan `riset_eth_scalping.png` |
| `results/` | Hasil yang dilaporkan: `best_*.json`, `s0`–`s5.json`, log optimasi, gambar |
| `results/trials/*.json.gz` | Semua 36.000 percobaan Optuna (parameter dan metrik data latih) |

Pembagian data: latih 2017-08-17 s.d. 2022-12-31, validasi 2023, 2024, uji 2025-01-01 s.d. 2026-12-12.

## Menjalankan ulang

```bash
pip install -r research/requirements.txt
cd research/results
gunzip -k trials/*.json.gz && mv trials/*.json .     # dibutuhkan s3, s5, s6
export PYTHONPATH=../code

python ../code/s1_explore.py                         # IC dan statistik deskriptif
python ../code/s0_baseline.py                        # baseline dashboard

# E1: biaya 0,075% per sisi
python ../code/s2_optimize.py 5m sharpe 3000
python ../code/s2_optimize.py 5m win80 3000
python ../code/s2_optimize.py 15m sharpe 3000
python ../code/s2_optimize.py 15m win80 3000
# E2: biaya rendah
TAG=_fee0 python ../code/s2_optimize.py 5m win80 2000 0.0
TAG=_fee2 python ../code/s2_optimize.py 5m win80 2000 0.0002
# E3: scalping murni (5m maks 12 candle, 15m maks 8 candle, minimal 300 transaksi/tahun)
TAG=_scalp HOLD5=12 MINPY=300 python ../code/s2_optimize.py 5m sharpe 2000
# E4: filter volatilitas
GATE=1 TAG=_gate_fee2 HOLD5=24 MINPY=100 python ../code/s2_optimize.py 5m sharpe 2000 0.0002
# (ulangi E2 sampai E4 untuk 15m dengan HOLD15=8 atau HOLD15=16)

python ../code/s3_evaluate.py
python ../code/s4_candidates.py 5m:sharpe:_gate_fee2 15m:win80:_fee2
python ../code/s5_robust.py
python ../code/s6_figs.py
```

Optimasi memakai seed 42, sehingga hasil dapat direproduksi pada versi pustaka yang sama.
Satu proses optimasi 3.000 percobaan butuh sekitar 2,5 menit (15m) sampai 5 menit (5m) pada 2 inti CPU.

## Kandidat terbaik (belum untuk produksi)

`results/best_5m_sharpe_gate_fee2.json`, peringkat 0. Entri hanya bila ATR14 ≥ 0,66% harga; bobot RSI +0,93,
MACD −0,73, Tren +0,09, Bollinger −0,12; ambang 78,4; TP 1,14 ATR, SL 7,66 ATR, maksimal 17 candle.
Data uji: 81 transaksi, win rate 77,8%, +0,17% per transaksi (biaya 0,02% per sisi), uji t 0,84,
DSR 0,003. Sedang diuji ke depan dengan parameter beku mulai 13 Desember 2026.

## Bab 7: indikator TradingView (s7)

```
cd research/code
S7_TRIALS=400 S7_RAND=200 python s7_tv_indicators.py   # sekitar 5 menit, 2 CPU
```

`tv_ind.py` berisi sembilan indikator bawaan TradingView (RSI, RSI-2 Connors, CMF, Ichimoku, CCI, ROC,
VWAP sesi, Supertrend, ADX/DMI) dan simulator dengan sinyal keluar bawaan. Keluaran: `results/s7.json`,
`results/log_s7.txt`, `results/trials/s7_trials.json.gz`. Kontrol entri acak berfilter volatilitas
(`results/s7_control.json`) dan Gambar 2 (`results/s7_tv_indicators.png`) dibuat di sesi analisis dari
konfigurasi terbaik di `s7.json`.
