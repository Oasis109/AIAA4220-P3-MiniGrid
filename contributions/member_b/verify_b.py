"""Independent archive audit. Run: python contributions/member_b/verify_b.py --repo ."""
import argparse,csv,json,hashlib,itertools
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--repo',default=str(Path(__file__).resolve().parents[2]));a=p.parse_args()
root=Path(a.repo);out=Path(__file__).resolve().parent
def read(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
checks=[]; rows=[]; pairs=[]
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for ax,roundname in zip(axes,['original_entropy000','revised_entropy001']):
    configs=[]; curves={'baseline':[],'curriculum':[]}
    for method in curves:
        for seed in range(3):
            d=root/'results'/roundname/'runs'/method/f'seed_{seed}'
            m=json.loads((d/'metadata.json').read_text());configs.append(m['config'])
            assert m['status']=='complete' and m['actual_steps']==1000000
            final=read(d/'final_episodes.csv');val=read(d/'validation_episodes.csv');lc=read(d/'learning_curve.csv')
            assert len(final)==200 and len(val)==2100 and len(lc)==21
            assert [int(r['step']) for r in lc]==list(range(0,1000001,50000))
            ys=[]
            for point in lc:
                group=[r for r in val if r['step']==point['step']]
                assert len(group)==100 and {int(r['episode_seed']) for r in group}==set(m['config']['validation_episode_seeds'])
                assert all(r['env_id']=='MiniGrid-DoorKey-6x6-v0' for r in group)
                rate=np.mean([int(r['success']) for r in group]);assert abs(rate-float(point['success_rate']))<1e-12
                expected='MiniGrid-DoorKey-5x5-v0' if method=='curriculum' and int(point['step'])<=200000 else 'MiniGrid-DoorKey-6x6-v0'
                assert point['training_env']==expected
                ys.append(rate)
            auc=float(np.trapz(ys,dx=50000)/1000000);reached=[i*50000 for i,y in enumerate(ys) if y>=.8]
            tm=json.loads((d/'training_metrics.json').read_text());assert abs(auc-tm['normalized_training_auc'])<1e-12
            assert (reached[0] if reached else None)==tm['first_80_percent_steps']
            curves[method].append(ys)
            stored=read(root/'results'/roundname/'analysis/per_seed_summary.csv')
            for env in ['MiniGrid-DoorKey-6x6-v0','MiniGrid-DoorKey-8x8-v0']:
                group=[r for r in final if r['env_id']==env];assert len(group)==100
                assert {int(r['episode_seed']) for r in group}==set(m['config']['test_episode_seeds'])
                lengths=[int(r['length']) for r in group if int(r['success'])]
                rate=float(np.mean([int(r['success']) for r in group]));ret=float(np.mean([float(r['episode_return']) for r in group]))
                old=next(r for r in stored if r['method']==method and int(r['seed'])==seed and r['env_id']==env)
                assert abs(rate-float(old['success_rate']))<1e-12 and abs(ret-float(old['mean_return']))<1e-12
                rows.append(dict(round=roundname,method=method,seed=seed,environment=env,success_rate=rate,mean_return=ret,median_success_steps=float(np.median(lengths)) if lengths else '',auc_6x6=auc,first80_steps=reached[0] if reached else '',training_seconds=tm['training_seconds']))
    assert all(c==configs[0] for c in configs)
    assert not set(configs[0]['test_episode_seeds']) & set(configs[0]['validation_episode_seeds'])
    for method,curveset in curves.items():
        v=np.array(curveset);x=np.arange(21)*50000
        line,=ax.plot(x,v.mean(0),label=method)
        for y in v:ax.plot(x,y,color=line.get_color(),alpha=.2,lw=.7)
        ax.fill_between(x,np.clip(v.mean(0)-v.std(0,ddof=1),0,1),np.clip(v.mean(0)+v.std(0,ddof=1),0,1),alpha=.15,color=line.get_color())
    ax.axvline(200000,color='gray',ls=':');ax.set(title=roundname,xlabel='Total environment steps',ylabel='6x6 validation success',ylim=(-.02,1.02));ax.legend()
    for env in ['MiniGrid-DoorKey-6x6-v0','MiniGrid-DoorKey-8x8-v0']:
        for metric in ['success_rate','mean_return','auc_6x6']:
            v={method:[r[metric] for r in rows if r['round']==roundname and r['method']==method and r['environment']==env] for method in curves}
            diff=np.array(v['curriculum'])-v['baseline'];boot=[np.mean(t) for t in itertools.product(diff,repeat=3)]
            lo,hi=np.quantile(boot,[.025,.975],method='inverted_cdf')
            pairs.append(dict(round=roundname,environment=env,metric=metric,baseline_mean=np.mean(v['baseline']),baseline_sd=np.std(v['baseline'],ddof=1),curriculum_mean=np.mean(v['curriculum']),curriculum_sd=np.std(v['curriculum'],ddof=1),difference=np.mean(diff),exact_bootstrap_low=lo,exact_bootstrap_high=hi))
    checks.append(roundname+': six runs, 1200 test episodes, 12600 validation episodes, configs, switch labels, AUC and threshold verified')
fig.suptitle('Mean +/- seed SD; faint lines: individual seeds; dotted line: curriculum switch');fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=180)
save('per_seed_verified.csv',rows);save('comparison_verified.csv',pairs)
manifest=json.loads((root/'results/MANIFEST.json').read_text());bad=[]
for item in manifest:
    data=(root/'results'/item['path']).read_bytes()
    if len(data)!=item['bytes'] or hashlib.sha256(data).hexdigest()!=item['sha256']:bad.append(item['path'])
checks.append(dict(manifest_files=len(manifest),byte_hash_mismatches=bad,note='Git CRLF conversion can change text byte hashes; investigate mismatches before alleging data changes'))
for path in (root/'results/original_entropy000/analysis/seed2_demo').glob('*.json'):
    d=json.loads(path.read_text());checks.append(dict(trajectory=path.name,success=d['success'],steps=d['steps'],actions=dict(Counter(t['action'] for t in d['trajectory'])),positions=len({tuple(t['position_after']) for t in d['trajectory']})))
(out/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(json.dumps(checks,indent=2))
