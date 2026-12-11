"""Paired 600k-to-1M continuation with replay of genuine post-opening states."""
import argparse
import copy
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from common import make_env, write_csv, write_json

class DoorReplay(gym.Wrapper):
    def __init__(self, seed, enabled, probability=0.3):
        self.probability = probability
        super().__init__(make_env("MiniGrid-DoorKey-6x6-v0"))
        self.rng = np.random.default_rng(seed)
        self.enabled = enabled
        self.elapsed = self.extra_steps = self.extra_starts = 0
        self.snapshot = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.replay = False
        # Four synchronous workers: 75k local steps = 300k training steps.
        if self.enabled and self.elapsed < 75000 and self.snapshot is not None and self.rng.random() < self.probability:
            w = self.unwrapped
            w.grid, w.carrying, w.agent_pos, w.agent_dir, w.step_count = copy.deepcopy(self.snapshot)
            obs = np.transpose(w.gen_obs()["image"], (2, 0, 1))
            self.replay = True
            self.extra_starts += 1
        self.door = next(o for o in self.unwrapped.grid.grid if o and o.type == "door")
        return obs, info

    def step(self, action):
        locked = self.door.is_locked
        result = self.env.step(action)
        self.elapsed += 1
        self.extra_steps += int(self.replay)
        if self.enabled and locked and self.door.is_open:
            w = self.unwrapped
            self.snapshot = copy.deepcopy((w.grid, w.carrying, w.agent_pos, w.agent_dir, w.step_count))
        return result

def evaluate(model, size, seed, postdoor):
    env = make_env(f"MiniGrid-DoorKey-{size}x{size}-v0")
    try:
        obs,_ = env.reset(seed=seed)
        w = env.unwrapped
        door = next(o for o in w.grid.grid if o and o.type=="door")
        if postdoor:
            key = next(o for o in w.grid.grid if o and o.type=="key")
            w.grid.set(*key.cur_pos,None)
            key.cur_pos = np.array([-1,-1])
            w.carrying = key
            door.is_open,door.is_locked = True,False
            x,y = door.cur_pos
            w.agent_pos,w.agent_dir = (x-1,y),0
            obs = np.transpose(w.gen_obs()["image"],(2,0,1))
        while True:
            action,_ = model.predict(obs,deterministic=True)
            obs,r,t,tr,_ = env.step(int(action))
            if t or tr:
                return dict(size=size,map_seed=seed,postdoor=postdoor,success=int(r>0))
    finally:
        env.close()

def run(seed,arm,checkpoint=None,probability=0.3):
    if not 0 <= probability <= 1:
        raise ValueError('Probability must be between zero and one')
    if checkpoint is None:
        checkpoint = Path(f"runs/formal_567/curriculum_567/seed_{seed}/checkpoints/step_600000.zip")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Supply a 600k curriculum checkpoint with --checkpoint: {checkpoint}")
    torch.set_num_threads(1)
    label = f"replay_{probability:g}" if arm == "replay" and probability != 0.3 else arm
    out=Path(f"runs/postdoor_1m/{label}/seed_{seed}")
    out.mkdir(parents=True,exist_ok=False)
    env=DummyVecEnv([lambda i=i: DoorReplay(seed+i,arm=="replay",probability) for i in range(4)])
    model=PPO.load(checkpoint,env=env,device="cpu")
    assert model.num_timesteps==600000
    model.set_random_seed(seed)
    model.learn(total_timesteps=400000,reset_num_timesteps=False)
    assert model.num_timesteps==1000000
    model.save(out/"final_model")
    write_json(out/"training.json",dict(replay_probability=probability if arm=="replay" else 0,steps=model.num_timesteps,extra_steps=sum(e.extra_steps for e in env.envs),extra_starts=sum(e.extra_starts for e in env.envs)))
    env.close()
    rows=[evaluate(model,size,s,post) for size in (6,8) for post in (False,True) for s in range(100000,100100)]
    write_csv(out/"episodes.csv",rows)
    print(arm,seed,"complete",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("arm",choices=["control","replay"])
    parser.add_argument("--checkpoint", type=Path, help="600k PPO checkpoint shared by both arms")
    parser.add_argument("--probability", type=float, default=0.3)
    args=parser.parse_args()
    run(args.seed,args.arm,args.checkpoint,args.probability)
