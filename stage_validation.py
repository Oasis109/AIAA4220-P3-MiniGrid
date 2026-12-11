from stage_comparison import DoorReplay,KeyReplay
from common import evaluate,load_config,write_csv
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import csv,sys,torch
seed=int(sys.argv[1])
arm=sys.argv[2]
cls=KeyReplay if arm=="key" else DoorReplay
torch.set_num_threads(1)
root=Path(f'runs/formal_567/curriculum_567/seed_{seed%3}')
env=DummyVecEnv([lambda i=i:cls(seed+i,arm!='control',.3) for i in range(4)])
model=PPO.load(root/'checkpoints/step_600000.zip',env=env,device='cpu')
model.set_random_seed(seed)
cfg=load_config('configs/formal_entropy001.json')
curve=[dict(seed=seed,step=int(r['step']),success_rate=float(r['success_rate'])) for r in csv.DictReader((root/'learning_curve.csv').open()) if int(r['step'])<=600000]
episodes=[]
for step in range(625000,1000001,25000):
    model.learn(25000,reset_num_timesteps=False)
    assert model.num_timesteps==step
    rows=evaluate(model,'MiniGrid-DoorKey-6x6-v0',cfg['validation_episode_seeds'],arm,seed,step,'validation')
    episodes.extend(rows)
    curve.append(dict(seed=seed,step=step,success_rate=sum(r['success'] for r in rows)/len(rows)))
    if step==1000000: print(arm,seed,curve[-1]['success_rate'],flush=True)
path=Path(f'runs/stage_comparison/{arm}/seed_{seed}/final_model.zip')
if not path.exists():
    path=Path(f'runs/postdoor_1m/{arm}/seed_{seed}/final_model.zip')
ref=PPO.load(path,device='cpu').policy.state_dict()
assert all(torch.equal(v,ref[k]) for k,v in model.policy.state_dict().items())
out=Path('outputs/stage_dense')
write_csv(out/f'{arm}_validation_seed{seed}.csv',curve)
write_csv(out/f'{arm}_validation_episodes_seed{seed}.csv',episodes)
