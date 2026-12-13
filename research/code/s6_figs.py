import json,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from core import *
from s3_evaluate import build,trades,rng
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(12,8.4))
# (a) IC
s1=json.load(open('s1.json'));names=['Tren','RSI','MACD','Bollinger','Skor\ndashboard'];x=np.arange(5)
for k,(iv,hz) in enumerate((('5m','12'),('15m','4'))):
    for j,(sp,c) in enumerate((('train','#7a63a0'),('valid','#e0a53a'),('test','#c2255c'))):
        ax[0,0].bar(x+k*0.42+j*0.13-0.27,s1[iv]['ic_trend_rsi_macd_bb_score'][sp][hz],0.13,color=c,alpha=1 if k==0 else .55,label=f'{sp}' if k==0 else None)
ax[0,0].axhline(0,color='#333',lw=.8);ax[0,0].set_xticks(x+0.07);ax[0,0].set_xticklabels(names)
ax[0,0].set_title('(a) IC Spearman komponen vs return 1 jam ke depan\nbatang pekat = 5m, pudar = 15m');ax[0,0].legend(title='periode',fontsize=8)
# (b) frontier
for iv,c in (('5m','#7a63a0'),('15m','#c2255c')):
    T=json.load(open(f'trials_{iv}_win80.json'))+json.load(open(f'trials_{iv}_sharpe.json'))
    ax[0,1].scatter([t['win']*100 for t in T if t.get('n',0)>300],[t['exp']*1e4 for t in T if t.get('n',0)>300],s=3,alpha=.3,color=c,label=f'ETH {iv}')
ax[0,1].axhline(0,color='#333',lw=.8);ax[0,1].axvline(80,color='#c2255c',ls='--',lw=.8);ax[0,1].set_ylim(-40,25)
ax[0,1].set_xlabel('Win rate (%)');ax[0,1].set_ylabel('Return bersih per transaksi (bp)')
ax[0,1].set_title('(b) 10.000 percobaan, biaya 0,075%/sisi, data latih\ntidak ada titik di kuadran kanan atas (win ≥80% dan untung)');ax[0,1].legend(fontsize=8,markerscale=4)
# (c) equity kandidat
d,A=build('5m');t=d['t'];p=json.load(open('best_5m_sharpe_gate_fee2.json'))['top'][0]['params']
P={k:p[k] for k in DEFAULT};W=[p[f'w_{k}'] for k in ('trend','rsi','macd','bb')];ex=dict(th=p['th'],tp=p['tp'],sl=p['sl'],hold=p['hold'],gate=p['gate'])
lo,hi,_=rng(t,'2017-08-01','2027-01-01')
for fee,c in ((0.0002,'#2fb383'),(0.00075,'#e0a53a'),(0.001,'#c2255c')):
    tr=trades(d,A,P,W,ex,lo,hi,fee);eq=np.cumsum(np.log1p(tr[:,2]));tt=t[tr[:,0].astype(int)].astype('datetime64[ms]')
    ax[1,0].plot(tt,np.expm1(eq)*100,color=c,lw=1.3,label=f'biaya {fee*100:.3g}%/sisi')
for a,b2,lbl in (('2023-01-01','2025-01-01','validasi'),('2025-01-01','2026-12-31','uji')):
    ax[1,0].axvspan(np.datetime64(a),np.datetime64(b2),color='#888',alpha=.08 if lbl=='validasi' else .16);ax[1,0].text(np.datetime64(a),ax[1,0].get_ylim()[1]*0.9 if False else 5,lbl,fontsize=8)
ax[1,0].set_yscale('symlog');ax[1,0].set_ylabel('Return kumulatif (%)');ax[1,0].legend(fontsize=8)
ax[1,0].set_title('(c) Kandidat terbaik 5m (filter volatilitas), 2017–2026')
# (d) win rate dan exp per tahun
s5=json.load(open('s5.json'));Y=s5['years'];ys=[y for y in Y if Y[y]['n']>0]
ax2=ax[1,1];ax2.bar(ys,[Y[y]['exp']*1e4 for y in ys],color=['#2fb383' if Y[y]['exp']>0 else '#c2255c' for y in ys])
for y in ys:ax2.text(y,Y[y]['exp']*1e4+2,f"{Y[y]['win']*100:.0f}%\nn={Y[y]['n']}",ha='center',fontsize=7.5)
ax2.set_ylabel('Return per transaksi (bp), biaya 0,02%');ax2.set_title('(d) Kandidat 5m per tahun: label = win rate dan jumlah transaksi');ax2.set_ylim(0,110)
fig.tight_layout();fig.savefig('riset_eth_scalping.png',dpi=150);print('ok')
