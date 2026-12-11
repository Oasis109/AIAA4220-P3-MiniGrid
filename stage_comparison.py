from pathlib import Path
import csv,sys,copy,numpy as np,torch
from postdoor_1m import DoorReplay
from common import make_env,write_csv,write_json
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
class KeyReplay(DoorReplay):
    def step(self,action):
        w=self.unwrapped
        empty=w.carrying is None
        result=self.env.step(action)
        self.elapsed+=1
        self.extra_steps+=int(self.replay)
        if empty and w.carrying is not None:
            self.snapshot=copy.deepcopy((w.grid,w.carrying,w.agent_pos,w.agent_dir,w.step_count))
        return result
def run(seed,arm):
    torch.set_num_threads(1)
    out=Path(f'runs/stage_comparison/{arm}/seed_{seed}')
    out.mkdir(parents=True,exist_ok=True)
    old=Path(f'runs/postdoor_1m/{arm}/seed_{seed}/final_model.zip')
    if old.exists():
        model=PPO.load(old,device='cpu')
    else:
        cls=KeyReplay if arm=='key' else DoorReplay
        env=DummyVecEnv([lambda i=i:cls(seed+i,arm!='control',.3) for i in range(4)])
        model=PPO.load(f'runs/formal_567/curriculum_567/seed_{seed%3}/checkpoints/step_600000.zip',env=env,device='cpu')
        model.set_random_seed(seed)
        model.learn(400000,reset_num_timesteps=False)
        model.save(out/'final_model')
        write_json(out/'training.json',dict(prefix_seed=seed%3,steps=model.num_timesteps,extra_starts=sum(e.extra_starts for e in env.envs),extra_steps=sum(e.extra_steps for e in env.envs)))
        env.close()
    assert model.num_timesteps==1000000
    env=make_env('MiniGrid-DoorKey-8x8-v0')
    rows=[]
    for layout in range(100000,100100):
        for start in ['normal','key','door']:
            obs,_=env.reset(seed=layout);w=env.unwrapped
            key=next(o for o in w.grid.grid if o and o.type=='key')
            door=next(o for o in w.grid.grid if o and o.type=='door')
            if start!='normal':
                x,y=key.cur_pos
                w.grid.set(x,y,None);w.carrying=key;key.cur_pos=np.array([-1,-1])
                if start=='key':
                    w.agent_pos=(x,y);w.agent_dir=0
                else:
                    door.is_locked=False;door.is_open=True
                    x,y=door.cur_pos;w.agent_pos=(x-1,y);w.agent_dir=0
                obs=np.transpose(w.gen_obs()['image'],(2,0,1))
            got=opened=False
            while True:
                a=int(model.predict(obs,deterministic=True)[0])
                obs,r,t,tr,_=env.step(a)
                got |= w.carrying is not None;opened |= door.is_open
                if t or tr:break
            rows.append(dict(layout=layout,start=start,key=int(got),door=int(opened),success=int(r>0)))
    env.close();write_csv(out/'episodes.csv',rows)
    print(seed,arm,'complete',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
