"""Run from the project root with the project Python environment."""
import sys
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from stable_baselines3 import PPO

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from common import evaluate, load_config, write_csv

torch.set_num_threads(1)
maps = range(200000, 200100)
steps = (250000, 500000, 750000, 1000000)
rows, scores = [], []
for method, folder in (("curriculum", "retrain_entropy001"), ("interleaved", "interleaved_entropy001")):
    for seed in (0, 1, 2):
        run = ROOT / "runs" / folder / method / f"seed_{seed}"
        meta = load_config(run / "metadata.json")
        cfg = meta["config"]
        assert meta["status"] == "complete" and meta["seed"] == seed and meta["method"] == method
        assert set(maps).isdisjoint(cfg["validation_episode_seeds"] + cfg["test_episode_seeds"])
        for step in steps:
            model = PPO.load(run / "checkpoints" / f"step_{step}.zip", device="cpu")
            assert model.num_timesteps == step
            episodes = evaluate(model, "MiniGrid-DoorKey-8x8-v0", maps, method, seed, step, "extra")
            rows.extend(episodes)
            scores.append(dict(method=method, seed=seed, step=step,
                               success_pct=sum(r["success"] for r in episodes)))
    means = [mean(r["success_pct"] for r in scores if r["method"] == method and r["step"] == s) for s in steps]
    plt.plot([s / 1000 for s in steps], means, marker="o", label=method)
write_csv(OUT / "episodes.csv", rows)
write_csv(OUT / "by_seed.csv", scores)
plt.xlabel("Training steps (thousands)")
plt.ylabel("8×8 success (%) · mean of 3 seeds")
plt.ylim(0, 100)
plt.xticks([s / 1000 for s in steps])
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "curve.png", dpi=180)
