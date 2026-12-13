import numpy as np, json, time
from core import *
t0=time.time();res={}
for iv in ['5m','15m']:
    d=cached(iv)
    c=d['c'];r=np.diff(np.log(c));t=d['t'][1:]
    out={'n':len(c),'start':str(np.datetime64(int(d['t'][0]),'ms')),'end':str(np.datetime64(int(d['t'][-1]),'ms'))}
    for sp in SPLITS:
        m=split_mask(t,sp);x=r[m]
        ac=[float(np.corrcoef(x[:-k],x[k:])[0,1]) for k in (1,2,3,6,12)]
        out[sp]={'bars':int(m.sum()),'ac_lag1_2_3_6_12':[round(v,4) for v in ac],'mean_bp':float(x.mean()*1e4),'sd_bp':float(x.std()*1e4)}
    # median ATR relatif (biaya vs gerak)
    a=atr(d['h'],d['l'],c,14);out['atr_pct_median']={sp:float(np.nanmedian((a/c)[split_mask(d['t'],sp)])*100) for sp in SPLITS}
    # information coefficient tiap komponen (default) vs return ke depan
    comp=components(d,DEFAULT);H={'5m':[3,6,12,24],'15m':[2,4,8,16]}[iv]
    ic={}
    for sp in SPLITS:
        m=split_mask(d['t'],sp);ic[sp]={}
        for hz in H:
            fr=np.full(len(c),np.nan);fr[:-hz]=np.log(c[hz:]/c[:-hz])
            row=[]
            for j,nm in enumerate(['trend','rsi','macd','bb']):
                ok=m&~np.isnan(comp[j])&~np.isnan(fr)
                from scipy.stats import spearmanr
                row.append(round(float(spearmanr(comp[j][ok],fr[ok])[0]),4))
            sc=score(comp,DEFAULT_W);ok=m&~np.isnan(sc)&~np.isnan(fr)
            row.append(round(float(spearmanr(sc[ok],fr[ok])[0]),4))
            ic[sp][hz]=row
    out['ic_trend_rsi_macd_bb_score']=ic
    res[iv]=out
json.dump(res,open('s1.json','w'),indent=1);print(json.dumps(res,indent=1));print('%.0fs'%(time.time()-t0))
