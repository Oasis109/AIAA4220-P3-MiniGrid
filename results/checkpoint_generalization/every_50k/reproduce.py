"""Evaluate archived checkpoints on the extra 8x8 map panel."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from common import evaluate, load_config, write_csv
from stable_baselines3 import PPO
import torch

METHODS = {"curriculum": "retrain_entropy001", "interleaved": "interleaved_entropy001",
           "interleaved_late": "late_entropy001"}
STEPS = range(50000, 1000001, 50000)
MAPS = range(200000, 200100)

def run(job):
    method, seed = job
    torch.set_num_threads(1)
    path = ROOT / "runs" / METHODS[method] / method / f"seed_{seed}"
    meta = load_config(path / "metadata.json")
    cfg = meta["config"]
    assert meta["status"] == "complete" and (meta["method"], meta["seed"]) == job
    assert set(MAPS).isdisjoint(cfg["validation_episode_seeds"] + cfg["test_episode_seeds"])
    rows = []
    for step in STEPS:
        model = PPO.load(path / "checkpoints" / f"step_{step}.zip", device="cpu")
        assert model.num_timesteps == step
        rows.extend(evaluate(model, "MiniGrid-DoorKey-8x8-v0", MAPS, method, seed, step, "extra"))
    return rows

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    jobs = [(method, seed) for method in METHODS for seed in range(3)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for batch in pool.map(run, jobs) for r in batch]
    key = lambda r: (r["method"], int(r["train_seed"]), int(r["step"]), int(r["episode_seed"]))
    indexed = {key(r): r for r in rows}
    assert len(indexed) == len(rows) == 18000
    with (OUT.parent / "episodes.csv").open() as stream:
        for old in csv.DictReader(stream):
            assert all(str(value) == old[field] for field, value in indexed[key(old)].items())
    scores, summary = [], []
    for method in METHODS:
        for step in STEPS:
            values = []
            for seed in range(3):
                episodes = [indexed[method, seed, step, m] for m in MAPS]
                pct = 100 * mean(r["success"] for r in episodes)
                scores.append(dict(method=method, step=step, seed=seed, success_pct=pct))
                values.append(pct)
            summary.append(dict(method=method, step=step, mean_success_pct=mean(values),
                                seed_sd_pp=stdev(values)))
        plt.plot(list(STEPS), [r["mean_success_pct"] for r in summary if r["method"] == method],
                 marker=".", label=method)
    write_csv(OUT / "episodes.csv", rows)
    write_csv(OUT / "by_seed.csv", scores)
    write_csv(OUT / "summary.csv", summary)
    plt.xlabel("Training steps")
    plt.ylabel("8×8 success (%) · mean of 3 seeds")
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "curve.png", dpi=180)

if __name__ == "__main__":
    main()
