from stage_comparison import *
from train import build_vec
from common import MinigridFeaturesExtractor,load_config,evaluate
seed=int(sys.argv[1])
torch.set_num_threads(1)
cfg=load_config("configs/formal_entropy001.json")
out=Path(f'outputs/stage_dense/prefix_{seed}')
root=Path(f'runs/formal_567/curriculum_567/seed_{seed}')
env=build_vec('MiniGrid-DoorKey-5x5-v0',cfg,seed,out/'initial')
model=PPO('CnnPolicy',env,seed=seed,device='cpu',policy_kwargs=dict(features_extractor_class=MinigridFeaturesExtractor,features_extractor_kwargs=dict(features_dim=128),normalize_images=False),**cfg['ppo'])
curve=[];episodes=[]
for step in range(0,600001,25000):
    if step:model.learn(25000,reset_num_timesteps=False)
    rows=evaluate(model,'MiniGrid-DoorKey-6x6-v0',cfg['validation_episode_seeds'],'prefix',seed,step,'validation')
    episodes.extend(rows)
    curve.append(dict(seed=seed,step=step,success_rate=sum(r['success'] for r in rows)/100))
    if step==200000:
        env.close()
        env=build_vec('MiniGrid-DoorKey-6x6-v0',cfg,seed,out/'target')
        model.set_env(env)
ref=PPO.load(root/'checkpoints/step_600000.zip',device='cpu').policy.state_dict()
assert all(torch.equal(v,ref[k]) for k,v in model.policy.state_dict().items())
write_csv(out/'curve.csv',curve)
write_csv(out/'episodes.csv',episodes)
print('verified prefix',seed,flush=True)
