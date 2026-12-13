"""Uji akhir 2025-2026 untuk kandidat dari eksperimen biaya rendah dan scalping."""
import json,numpy as np
from core import *
from s3_evaluate import build,trades,rng,FEES
import sys
C=[tuple(x.split(':')) for x in sys.argv[1:]] or [('15m','win80','_fee2'),('15m','win80','_fee0'),('5m','win80','_fee0'),('5m','win80','_fee2'),('15m','sharpe','_scalp_fee2'),('5m','sharpe','_scalp_fee2'),('15m','sharpe','_scalp'),('5m','sharpe','_scalp')]
out={};cache={}
for iv,obj,tag in C:
    if iv not in cache:cache[iv]=build(iv)
    d,A=cache[iv];t=d['t'];per={'5m':5,'15m':15}[iv]
    b=json.load(open(f'best_{iv}_{obj}{tag}.json'));p=b['top'][0]['params']
    P={k:p[k] for k in DEFAULT}
    if P['ema_f']>=P['ema_s']:P['ema_f']=max(5,P['ema_s']//3)
    W=[p[f'w_{k}'] for k in ('trend','rsi','macd','bb')];ex=dict(th=p['th'],tp=p['tp'],sl=p['sl'],hold=p['hold'])
    if 'gate' in p:ex['gate']=p['gate']
    lo,hi,nb=rng(t,*SPLITS['test']);yrs=nb*per/60/24/365
    r={'fee_opt':b['fee'],'params':p,'train':b['top'][0]['train'],'valid':b['top'][0]['valid'],'test':{}}
    for fee in FEES:
        tr=trades(d,A,P,W,ex,lo,hi,fee);s=stats(tr,yrs)
        if len(tr):s['hold_med_bars']=float(np.median(tr[:,1]-tr[:,0]))
        r['test'][str(fee)]=s
    out[f'{iv}_{obj}{tag}']=r
    tf=r['test'][str(b['fee'])]
    print(f"{iv} {obj}{tag} (biaya opt {b['fee']}): TEST n={tf['n']} win={tf['win']:.3f} exp={tf['exp']*1e4:.1f}bp pf={tf['pf']:.2f} total={tf['total']:.3f} mdd={tf['mdd']:.3f} hold_med={tf.get('hold_med_bars')} | @0.075%: win={r['test']['0.00075']['win']:.3f} exp={r['test']['0.00075']['exp']*1e4:.1f}bp")
json.dump(out,open('s4.json','w'),indent=1,default=float)
