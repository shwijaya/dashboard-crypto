import numpy as np,json
from core import *
out={}
for iv in ['5m','15m']:
    d=cached(iv);t=d['t'];A=atr(d['h'],d['l'],d['c'],14)
    s=score(components(d,DEFAULT),DEFAULT_W);ent=crosses_up(s,65)
    out[iv]={}
    for sp in SPLITS:
        m=split_mask(t,sp);lo=int(np.argmax(m));hi=int(len(t)-np.argmax(m[::-1]));yrs=m.sum()*{'5m':5,'15m':15}[iv]/60/24/365
        for fee in (0.00075,0.001,0.0):
            tr=simulate(d['o'],d['h'],d['l'],d['c'],A,ent,1.5,1.5,48 if iv=='5m' else 16,fee,1,lo,hi)
            out[iv][f'{sp}_fee{fee}']={k:(round(v,4) if isinstance(v,float) else v) for k,v in stats(tr,yrs).items()}
json.dump(out,open('s0.json','w'),indent=1);print(json.dumps(out,indent=1))
