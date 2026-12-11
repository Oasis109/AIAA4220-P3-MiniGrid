import csv,time
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
p=Path('outputs/stage_dense')
def series(f):
    with f.open() as stream:
        return {int(r['step']):float(r['success_rate'])*100 for r in csv.DictReader(stream)}
seeds=[0,1,2,12,13,14]
styles=[('control','No replay','#204f75','o-'),('key','After key pickup','#b17c17','s--'),('replay','After door opening','#b84344','D:')]
while not all((p/f'prefix_{i}/curve.csv').exists() for i in range(3)):time.sleep(30)
fig,(ax,zoom)=plt.subplots(2,1,figsize=(11,8),height_ratios=[1.25,1])
fig.subplots_adjust(top=.84,bottom=.12,hspace=.34,left=.1,right=.97)
x=np.arange(0,1001,25)
with (p/'validation_6x6.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['method','step']+[f'seed_{s}_pct' for s in seeds]+['mean_pct','sd_pct'])
    for arm,label,c,style in styles:
        vals=[]
        for seed in seeds:
            d=series(p/f'prefix_{seed%3}/curve.csv')
            d.update({k:v for k,v in series(p/f'{arm}_validation_seed{seed}.csv').items() if k>600000})
            vals.append([d[k*1000] for k in x])
        y=np.mean(vals,axis=0)
        for k,v,m in zip(x,np.array(vals).T,y):w.writerow([arm,k*1000,*v,m,np.std(v,ddof=1)])
        print(label,y[-1])
        if arm=='control': ax.plot(x[:25],y[:25],color='#66778a',marker='.',label='Shared curriculum')
        for a in [ax,zoom]:a.plot(x[24:],y[24:],style,color=c,label=label,ms=4,lw=2)
ax.set(xlim=(0,1000),ylim=(-2,104),ylabel='6×6 validation success (%)')
ax.axvline(200,color='#8999a9',ls='--');ax.text(212,10,'Switch to 6×6')
zoom.set(xlim=(599,1001),xlabel='Training environment steps (thousands)',ylabel='6×6 validation success (%)',title='Last 400k steps · expanded vertical scale')
for a in [ax,zoom]:
    a.axvspan(600,900,color='#e6c789',alpha=.19);a.grid(axis='y',alpha=.22);a.spines[['right','top']].set_visible(False)
ax.text(750,10,'30% replay window',ha='center')
fig.suptitle('6×6 validation curves by replay strategy',fontsize=21,color='#193653')
fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.93),ncol=4,frameon=False)
fig.text(.1,.025,'100 fixed full-task maps every 25k steps  ·  3 shared prefixes  ·  6 continuation seeds per method',fontsize=11)
for ext in ['png','svg']:fig.savefig(p/f'validation_6x6.{ext}',dpi=200)
