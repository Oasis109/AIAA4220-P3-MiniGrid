"""Read-only model diagnostics; never updates weights or replaces formal results."""
import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from minigrid.core.actions import Actions
from minigrid.minigrid_env import MiniGridEnv
from common import load_config, make_env, write_csv, write_json

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))

def audit(root):
    records=[]
    all_meta=[]
    for path in sorted(root.glob('*/seed_*/metadata.json')):
        meta=load_config(path);all_meta.append(meta)
        changed=[name for name,digest in meta['source_sha256'].items()
                 if not Path(name).exists() or sha(name)!=digest]
        version_diff={p:dict(saved=v,current=importlib.metadata.version(p))
                      for p,v in meta['versions'].items() if importlib.metadata.version(p)!=v}
        rows=read_rows(path.parent/'learning_curve.csv')
        records.append(dict(run=str(path.parent),status=meta['status'],actual_steps=meta['actual_steps'],
            source_mismatches=changed,version_mismatches=version_diff,
            recorded_device=meta['resolved_device'],platform=meta['platform'],
            learning_steps=[int(r['step']) for r in rows],
            training_envs=sorted(set(r['training_env'] for r in rows)),
            config_matches_current=meta['config']==load_config('configs/formal.json')))
    return dict(runs=records,all_configs_equal=all(m['config']==all_meta[0]['config'] for m in all_meta),
        all_recorded_sources_equal=all(m['source_sha256']==all_meta[0]['source_sha256'] for m in all_meta),
        all_versions_equal=all(m['versions']==all_meta[0]['versions'] for m in all_meta),
        all_platforms_equal=len({m['platform'] for m in all_meta})==1)

def evaluate_diagnostic(model,env_id,seeds,method,deterministic,replicate):
    env=make_env(env_id)
    episodes=[]
    counts=Counter();sum_prob=np.zeros(7);sum_entropy=0.;steps=0
    try:
        for episode_seed in seeds:
            # Reproducible, separate action-sampling RNG for each episode and replicate.
            action_seed=2_000_000+replicate*1_000_000+episode_seed
            torch.manual_seed(action_seed)
            obs,_=env.reset(seed=episode_seed)
            total=0.;length=0;done=False;positions=set();own=Counter()
            while not done:
                positions.add(tuple(env.unwrapped.agent_pos))
                with torch.no_grad():
                    tensor,_=model.policy.obs_to_tensor(obs)
                    dist=model.policy.get_distribution(tensor)
                    prob=dist.distribution.probs[0].cpu().numpy()
                    action=int(dist.get_actions(deterministic=deterministic).item())
                sum_prob+=prob;sum_entropy+=float(-(prob*np.log(np.maximum(prob,1e-12))).sum())
                counts[action]+=1;own[action]+=1;steps+=1
                obs,reward,terminated,truncated,_=env.step(action)
                total+=float(reward);length+=1;done=terminated or truncated
            episodes.append(dict(method=method,train_seed=2,env_id=env_id,
                mode='deterministic' if deterministic else 'stochastic',replicate=replicate,
                episode_seed=episode_seed,action_seed=action_seed,
                success=int(total>0),episode_return=total,length=length,
                terminated=int(terminated),truncated=int(truncated),
                distinct_positions=len(positions),done_action_count=own[6]))
    finally:
        env.close()
    return episodes,dict(method=method,env_id=env_id,mode='deterministic' if deterministic else 'stochastic',
        replicate=replicate,episodes=len(episodes),successes=sum(r['success'] for r in episodes),
        success_rate=float(np.mean([r['success'] for r in episodes])),
        mean_return=float(np.mean([r['episode_return'] for r in episodes])),
        mean_length=float(np.mean([r['length'] for r in episodes])),
        total_steps=steps,mean_policy_entropy=sum_entropy/steps,
        mean_done_probability=float(sum_prob[6]/steps),
        done_action_fraction=counts[6]/steps,
        **{f'action_{a.name}_count':counts[a.value] for a in Actions})

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='outputs/diagnostics/seed2_check')
    p.add_argument('--finalize-existing',action='store_true',help='Reuse saved episode/summary CSVs after a report-writing failure')
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=args.finalize_existing)
    cached_rows=read_rows(out/'episode_results.csv') if args.finalize_existing else []
    cached_summary=read_rows(out/'summary.csv') if args.finalize_existing else []
    torch.set_num_threads(1)
    root=Path('runs/formal');config=load_config('configs/formal.json')
    audit_data=audit(root);write_json(out/'audit.json',audit_data)
    # Inspect the installed environment, rather than assuming what the done action means.
    (out/'installed_env_step.txt').write_text(inspect.getsource(MiniGridEnv.step))
    all_rows=[];summary=[];model_checks=[];comparisons=[];training=[]
    for method in ('baseline','curriculum'):
        directory=root/method/'seed_2'
        final=directory/'final_model.zip';checkpoint=directory/'checkpoints/step_1000000.zip'
        model=PPO.load(final,device='cpu');model.policy.set_training_mode(False)
        checkpoint_model=PPO.load(checkpoint,device='cpu')
        weights_equal=all(torch.equal(t,checkpoint_model.policy.state_dict()[k])
                          for k,t in model.policy.state_dict().items())
        model_checks.append(dict(method=method,model_sha256=sha(final),checkpoint_sha256=sha(checkpoint),
            weights_equal_to_last_checkpoint=weights_equal,loaded_steps=model.num_timesteps,
            seed=model.seed,n_envs=model.n_envs,n_steps=model.n_steps,batch_size=model.batch_size,
            n_epochs=model.n_epochs,learning_rate=model.learning_rate,gamma=model.gamma,
            ent_coef=model.ent_coef,observation_shape=list(model.observation_space.shape),
            n_actions=int(model.action_space.n),normalize_images=model.policy.normalize_images,
            policy_class=type(model.policy).__name__,extractor=type(model.policy.features_extractor).__name__,
            features_dim=model.policy.features_extractor.features_dim,
            n_updates=model._n_updates,parameter_count=sum(x.numel() for x in model.policy.parameters())))
        original=read_rows(directory/'final_episodes.csv')
        for env_id in ('MiniGrid-DoorKey-6x6-v0','MiniGrid-DoorKey-8x8-v0'):
            for rep in (-1,0,1,2):
                det=rep==-1
                if args.finalize_existing:
                    mode='deterministic' if det else 'stochastic'
                    rows=[dict(r) for r in cached_rows if r['method']==method and r['env_id']==env_id and r['mode']==mode and int(r['replicate'])==rep]
                    stats=dict(next(r for r in cached_summary if r['method']==method and r['env_id']==env_id and r['mode']==mode and int(r['replicate'])==rep))
                    assert len(rows)==len(config['test_episode_seeds'])
                    for row in rows:
                        for k in ('train_seed','replicate','episode_seed','action_seed','success','length','terminated','truncated','distinct_positions','done_action_count'):row[k]=int(row[k])
                        row['episode_return']=float(row['episode_return'])
                else:
                    rows,stats=evaluate_diagnostic(model,env_id,config['test_episode_seeds'],method,det,rep)
                all_rows.extend(rows);summary.append(stats)
                if det:
                    saved={int(r['episode_seed']):r for r in original if r['env_id']==env_id}
                    mismatch=[]
                    for row in rows:
                        old=saved[row['episode_seed']]
                        if any(int(old[k])!=row[k] for k in ('success','length','terminated','truncated')) or abs(float(old['episode_return'])-row['episode_return'])>1e-10:
                            mismatch.append(row['episode_seed'])
                    comparisons.append(dict(method=method,env_id=env_id,n_episodes=len(rows),mismatched_seeds=mismatch))
                write_csv(out/'episode_results.csv',all_rows)
                write_csv(out/'summary.csv',summary)
                print(method,env_id,stats['mode'],rep,'success=',stats['success_rate'],flush=True)
        count=0;successful=0;first=None;times=[]
        for path in sorted((directory/'monitor').glob('*/*.monitor.csv')):
            with path.open() as f:
                next(f);r=list(csv.DictReader(f))
            count+=len(r);successful+=sum(float(x['r'])>0 for x in r)
            times.extend(float(x['t']) for x in r if float(x['r'])>0)
        training.append(dict(method=method,completed_training_episodes=count,
            successful_training_episodes=successful,
            earliest_success_wall_seconds_within_phase=min(times) if times else None,
            note='Monitor time resets at curriculum phase boundary; not comparable global first-success time.'))
    write_json(out/'model_checks.json',model_checks)
    write_json(out/'deterministic_reproduction.json',comparisons)
    write_json(out/'training_episode_counts.json',training)
    assert all(not r['mismatched_seeds'] for r in comparisons),'Formal evaluation not reproduced'
    assert all(r['weights_equal_to_last_checkpoint'] and r['loaded_steps']==1000000 for r in model_checks)
    print('Finished; formal results unchanged. Three stochastic repeats are action RNG repeats, not new training seeds.',flush=True)

if __name__=='__main__':main()
