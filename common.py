"""Shared observation pipeline, official tutorial CNN, and episode evaluation."""
import csv
import hashlib
import json
from pathlib import Path
import gymnasium as gym
import minigrid  # registers environments
import numpy as np
import torch
from torch import nn
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class MinigridFeaturesExtractor(BaseFeaturesExtractor):
    """Architecture from https://minigrid.farama.org/content/training/ ."""
    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        self.cnn = nn.Sequential(
            nn.Conv2d(observation_space.shape[0], 16, (2, 2)), nn.ReLU(),
            nn.Conv2d(16, 32, (2, 2)), nn.ReLU(),
            nn.Conv2d(32, 64, (2, 2)), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            size = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]
        self.linear = nn.Sequential(nn.Linear(size, features_dim), nn.ReLU())
    def forward(self, observations):
        return self.linear(self.cnn(observations))

class ChannelFirst(gym.ObservationWrapper):
    """Explicit transpose: MiniGrid uses symbolic uint8 values, not RGB pixels."""
    def __init__(self, env):
        super().__init__(env)
        space = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.transpose(space.low, (2, 0, 1)),
            high=np.transpose(space.high, (2, 0, 1)), dtype=space.dtype)
    def observation(self, observation):
        return np.transpose(observation, (2, 0, 1))

def make_env(env_id, render=False):
    return ChannelFirst(ImgObsWrapper(gym.make(
        env_id, render_mode="rgb_array" if render else None)))

def load_config(path):
    return json.loads(Path(path).read_text())

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")

def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def source_hashes():
    base = Path(__file__).parent
    return {str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
            for pattern in ("*.py", "configs/*.json", "requirements*.txt")
            for p in sorted(base.glob(pattern))}

def evaluate(model, env_id, episode_seeds, method, train_seed, step, split):
    env = make_env(env_id)
    rows = []
    try:
        for episode_seed in episode_seeds:
            obs, _ = env.reset(seed=int(episode_seed))
            done = False
            total, length = 0.0, 0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(int(action))
                total += float(reward)
                length += 1
                done = terminated or truncated
            rows.append(dict(method=method, train_seed=train_seed, step=step,
                split=split, env_id=env_id, episode_seed=int(episode_seed),
                success=int(total > 0), episode_return=total, length=length,
                terminated=int(terminated), truncated=int(truncated)))
    finally:
        env.close()
    return rows

def summarize(rows):
    successful = [r["length"] for r in rows if r["success"]]
    return dict(success_rate=float(np.mean([r["success"] for r in rows])),
        mean_return=float(np.mean([r["episode_return"] for r in rows])),
        median_success_steps=float(np.median(successful)) if successful else None)
