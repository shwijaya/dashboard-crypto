"""s10: Stoch RSI (14, 14, 3, 3) dan kombinasinya dengan Squeeze Momentum (s9), long dan short.
Sinyal di penutupan candle, eksekusi di open berikutnya, satu posisi, stop loss dicek lebih dulu.
Aturan kombinasi dipilih dari data sebelum 2025; data sejak 2025 hanya untuk menguji."""
import ctypes, json, os, subprocess, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/dashboard-crypto/scripts")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import journal as J, s9_squeeze as Q
C = r"""
int sim(int n,const double*o,const double*h,const double*l,const double*c,const double*a,const unsigned char*en,const unsigned char*ex,
 int sd,double slk,double tpk,int hold,int*oi,int*oj,double*ox){int m=0,fr=0;
 for(int i=0;i<n-1;i++){if(!en[i]||i<fr||!(a[i]>0))continue;int e=i+1,j,k=-1;double p=o[e],sl=p-sd*slk*a[i],tp=p+sd*tpk*a[i],x=0;int hard=0;
  for(j=e;j<n;j++){
   if(slk>0&&(sd>0?l[j]<=sl:h[j]>=sl)){x=sl;if(j>e&&(sd>0?o[j]<sl:o[j]>sl))x=o[j];k=j;hard=1;break;}
   if(tpk>0&&(sd>0?h[j]>=tp:l[j]<=tp)){x=tp;k=j;hard=1;break;}
   if(ex[j]||(hold>0&&j-e+1>=hold)){if(j+1>=n)break;x=o[j+1];k=j;break;}}
  if(k<0)break;oi[m]=i;oj[m]=k;ox[m]=sd*(x/p-1);m++;fr=hard?k+1:k;}
 return m;}"""
open("/tmp/s10.c", "w").write(C); subprocess.check_call("gcc -O3 -shared -fPIC -o /tmp/s10.so /tmp/s10.c", shell=True)
L = ctypes.CDLL("/tmp/s10.so"); P = ctypes.c_void_p
L.sim.argtypes = [ctypes.c_int] + [P] * 7 + [ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int] + [P] * 3

def sim(d, a, en, ex, sd, sl=0, tp=0, hold=0):
    n = len(a); i, j, x = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n)
    A = [np.ascontiguousarray(z, t) for z, t in ((d["o"], "f8"), (d["h"], "f8"), (d["l"], "f8"), (d["c"], "f8"), (a, "f8"), (en, "u1"), (ex, "u1"))]
    m = L.sim(n, *[z.ctypes.data for z in A], sd, sl, tp, hold, i.ctypes.data, j.ctypes.data, x.ctypes.data)
    return i[:m], j[:m], x[:m] - 2 * Q.FEE[sd]

def stoch(c, p=14, q=14):
    df = np.diff(c, prepend=c[0]); al = 1 / p
    up = pd.Series(np.maximum(df, 0)).ewm(alpha=al, adjust=False).mean().values; dn = pd.Series(np.maximum(-df, 0)).ewm(alpha=al, adjust=False).mean().values
    r = pd.Series(np.where(up + dn > 0, 100 * up / np.where(up + dn > 0, up + dn, 1), 50.0)); lo, hi = r.rolling(q).min().values, r.rolling(q).max().values
    with np.errstate(all="ignore"): s = np.where(hi > lo, 100 * (r.values - lo) / (hi - lo), 50.0)
    s[:p + q] = np.nan
    sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]
    K = np.round((sh(s, 2) + sh(s, 1) + s) / 3, 6); D = np.round((sh(K, 2) + sh(K, 1) + K) / 3, 6)
    return K, D

def rules(d, on, v, K, D):
    """Semua aturan: nama -> (masuk long, keluar long, masuk short, keluar short, sl)."""
    pv = lambda x: np.r_[np.nan, x[:-1]]
    c = d["c"]; E = J.ema(c, 100); up = (pv(K) <= pv(D)) & (K > D); dn = (pv(K) >= pv(D)) & (K < D)
    bu, be = up & (K < 20), dn & (K > 80); ri, fa = v > pv(v), v < pv(v)
    q = Q.entries(d, on, v, "T"); no = np.zeros(len(c), bool); R = {}
    R["F5|opp"] = (bu, be, be, bu, 0); R["F5|opp+sl"] = (bu, be, be, bu, 1.5); R["F5|cross"] = (bu, dn, be, up, 0)
    R["F4|mom"] = (q[0], fa, q[1], ri, 0)
    ent = {"A konfirmasi": (q[0] & (K > D) & (K < 80), q[1] & (K < D) & (K > 20)),      # sinyal F4, Stoch RSI searah dan belum jenuh
           "B pullback": (bu & (v > 0) & (c > E), be & (v < 0) & (c < E)),                 # momentum searah tren, Stoch RSI memicu saat koreksi
           "B2 pullback<50": (up & (pv(K) < 20) & (v > 0) & (c > E), dn & (pv(K) > 80) & (v < 0) & (c < E)),
           "C balik arah": (bu & ri, be & fa)}                                             # Stoch RSI memicu, momentum mulai berbalik
    for n, (a, b) in ent.items():
        R[n + "|mom"] = (a, fa, b, ri, 0); R[n + "|mom+sl"] = (a, fa, b, ri, 1.5)
        R[n + "|opp+sl"] = (a, be, b, bu, 1.5); R[n + "|zero+sl"] = (a, v < 0, b, v > 0, 1.5)
    return R

def st(x): return [len(x), round(float((x > 0).mean()), 4), round(float(x.mean()), 6), round(float(x.std(ddof=1) / len(x) ** .5), 6)] if len(x) > 1 else [len(x), None, None, None]

if __name__ == "__main__":
    res = {}
    for sym in J.SYMBOLS:
        for iv in J.TFS:
            d = J.load(Q.R, sym, iv, 0); a = J.atr_series(d["h"], d["l"], d["c"]); on, v = Q.squeeze(d); K, D = stoch(d["c"])
            for nm, r in rules(d, on, v, K, D).items():
                for sd in (1, -1):
                    i, j, x = sim(d, a, r[0 if sd > 0 else 2], r[1 if sd > 0 else 3], sd, r[4]); t = d["t"][i]
                    res[f"{sym[:3]}|{iv}|{nm}|{'long' if sd > 0 else 'short'}"] = dict(all=st(x), pre=st(x[t < Q.T25]), test=st(x[t >= Q.T25]), train=st(x[t < Q.T23]), valid=st(x[(t >= Q.T23) & (t < Q.T25)]), bars=round(float((j - i).mean()), 1) if len(i) else None)
    json.dump(res, open("/home/claude/research-data/research/results/s10_stochrsi.json", "w"), indent=0)
