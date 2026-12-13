import json,math,numpy as np
from core import *
from s3_evaluate import build,trades,rng,dsr
from scipy.stats import skew,kurtosis
iv,tag='5m','_gate_fee2'
d,A=build(iv);t=d['t']
b=json.load(open(f'best_{iv}_sharpe{tag}.json'));p=b['top'][0]['params']
P={k:p[k] for k in DEFAULT};W=[p[f'w_{k}'] for k in ('trend','rsi','macd','bb')]
ex=dict(th=p['th'],tp=p['tp'],sl=p['sl'],hold=p['hold'],gate=p['gate'])
print('params',{k:round(v,4) if isinstance(v,float) else v for k,v in p.items()})
out={'params':p}
def yrs(nb):return nb*5/60/24/365
for fee in (0.0002,0.00075,0.001):
    lo,hi,nb=rng(t,*SPLITS['test']);tr=trades(d,A,P,W,ex,lo,hi,fee);r=tr[:,2]
    rs=np.random.default_rng(0);boot=[rs.choice(r,len(r)).mean() for _ in range(5000)];wb=[(rs.choice(r,len(r))>0).mean() for _ in range(5000)]
    tst=r.mean()/r.std()*math.sqrt(len(r))
    T=json.load(open(f'trials_{iv}_sharpe{tag}.json'));srs=np.array([x['sharpe']/math.sqrt(x['per_year']) for x in T if x.get('n',0)>30 and x.get('per_year') and x['sharpe']==x['sharpe']])
    ds,sr0=dsr(r.mean()/r.std(),len(r),float(skew(r)),float(kurtosis(r,fisher=False)),srs)
    o=dict(stats(tr,yrs(nb)),t_stat=tst,exp_ci95=[float(np.percentile(boot,2.5)),float(np.percentile(boot,97.5))],win_ci95=[float(np.percentile(wb,2.5)),float(np.percentile(wb,97.5))],dsr=ds,
           avg_win=float(r[r>0].mean()),avg_loss=float(r[r<=0].mean()),exit_mix={k:float((tr[:,3]==i).mean()) for i,k in enumerate(['tp','sl','time'])},hold_med_min=float(np.median(tr[:,1]-tr[:,0])*5))
    out[f'test_fee{fee}']=o
    print(f'TEST fee {fee}: n={o["n"]} win={o["win"]:.3f} CI{[round(x,3) for x in o["win_ci95"]]} exp={o["exp"]*1e4:.1f}bp CI{[round(x*1e4,1) for x in o["exp_ci95"]]} t={tst:.2f} DSR={ds:.3f} avgW={o["avg_win"]*1e4:.0f} avgL={o["avg_loss"]*1e4:.0f} exits={ {k:round(v,2) for k,v in o["exit_mix"].items()} } total={o["total"]:.3f} mdd={o["mdd"]:.3f}')
# per tahun
Y={}
for y in range(2018,2027):
    a,b2,nb=rng(t,f'{y}-01-01',f'{y+1}-01-01');tr=trades(d,A,P,W,ex,a,b2,0.0002);s=stats(tr,yrs(nb));Y[y]=s
    print(y,s['n'],round(s['win'],3) if s['n'] else None,round(s['exp']*1e4,1) if s['n'] else None,round(s['total'],3) if s['n'] else None)
out['years']=Y
# sensitivitas: ubah tiap parameter numerik +-10% dan +-25%, lihat exp & win di VALID+TEST (2023-2026)
lo,hi,nb=rng(t,'2023-01-01','2027-01-01');base=stats(trades(d,A,P,W,ex,lo,hi,0.0002),yrs(nb))
sens=[]
for k in list(DEFAULT)+['th','tp','sl','hold','gate']:
    for f in (0.75,0.9,1.1,1.25):
        P2=dict(P);W2=list(W);ex2=dict(ex)
        if k in P2:
            v=P2[k]*f;P2[k]=max(2,int(round(v))) if isinstance(P[k],int) else v
            if P2['ema_f']>=P2['ema_s']:continue
        else:
            v=ex2[k]*f;ex2[k]=max(1,int(round(v))) if k=='hold' else v
        s=stats(trades(d,A,P2,W2,ex2,lo,hi,0.0002),yrs(nb));sens.append((k,f,s['n'],s['win'],s['exp']))
pos=sum(1 for x in sens if x[4]>0);w8=sum(1 for x in sens if x[3]>=0.8)
print('base 2023-26:',base['n'],round(base['win'],3),round(base['exp']*1e4,1),'| sensitivitas:',len(sens),'variasi,',pos,'tetap untung,',w8,'win>=80%')
for x in sens:
    if x[4]<=0 or x[3]<0.7:print('  lemah:',x[0],x[1],x[2],round(x[3],3),round(x[4]*1e4,1))
out['sens']=sens;out['base_2023_26']=base
json.dump(out,open('s5.json','w'),indent=1,default=float)
