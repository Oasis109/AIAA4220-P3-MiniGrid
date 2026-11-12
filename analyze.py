"""Aggregate independent training seeds; never pool episodes as independent models."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import load_config, write_csv, write_json

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def bootstrap(values, rng):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None, None
    means = rng.choice(values, (10000, len(values)), replace=True).mean(axis=1)
    return tuple(float(v) for v in np.quantile(means, [0.025, 0.975]))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/formal")
    p.add_argument("--output", default="outputs/formal")
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4220)
    per_seed, curves, metadata_list = [], defaultdict(list), []
    for path in sorted(Path(args.runs).glob("*/seed_*/metadata.json")):
        meta = load_config(path)
        if meta["status"] != "complete":
            raise ValueError(f"Incomplete run: {path}")
        metadata_list.append(meta)
        groups = defaultdict(list)
        for row in read_csv(path.parent / "final_episodes.csv"):
            groups[row["env_id"]].append(row)
        tm = load_config(path.parent / "training_metrics.json")
        for env_id, episodes in groups.items():
            lengths = [int(r["length"]) for r in episodes if int(r["success"])]
            per_seed.append(dict(method=meta["method"], seed=meta["seed"], env_id=env_id,
                n_episodes=len(episodes), success_rate=np.mean([int(r["success"]) for r in episodes]),
                mean_return=np.mean([float(r["episode_return"]) for r in episodes]),
                median_success_steps=float(np.median(lengths)) if lengths else None, **tm))
        curves[meta["method"]].append(read_csv(path.parent / "learning_curve.csv"))
    if not per_seed:
        raise ValueError("No complete runs found")
    configs = [m["config"] for m in metadata_list]
    if any(c != configs[0] for c in configs):
        raise ValueError("Do not combine runs with different configurations")
    formal = configs[0].get("kind") == "formal"
    expected = set(configs[0]["seeds"])
    coverage = {method: sorted(m["seed"] for m in metadata_list if m["method"] == method)
                for method in ("baseline", "curriculum")}
    complete = all(set(seeds) == expected for seeds in coverage.values())
    if formal and not complete:
        raise ValueError(f"Formal comparison requires all configured seeds: {coverage}")
    write_csv(out / "per_seed_summary.csv", per_seed)
    metrics = ("success_rate", "mean_return", "median_success_steps", "normalized_training_auc",
               "training_seconds", "evaluation_seconds", "total_wall_seconds")
    summary = []
    for method in sorted(curves):
        for env_id in sorted({r["env_id"] for r in per_seed}):
            subset = [r for r in per_seed if r["method"] == method and r["env_id"] == env_id]
            for metric in metrics:
                values = [r[metric] for r in subset if r[metric] is not None]
                lo, hi = bootstrap(values, rng)
                summary.append(dict(method=method, env_id=env_id, metric=metric,
                    n_valid_seeds=len(values), mean=float(np.mean(values)) if values else None,
                    seed_std=float(np.std(values, ddof=1)) if len(values)>1 else None,
                    bootstrap95_low=lo, bootstrap95_high=hi))
    write_csv(out / "summary.csv", summary)
    paired = []
    for env_id in sorted({r["env_id"] for r in per_seed}):
        for metric in ("success_rate", "mean_return", "normalized_training_auc"):
            b = {r["seed"]:r[metric] for r in per_seed if r["method"]=="baseline" and r["env_id"]==env_id}
            c = {r["seed"]:r[metric] for r in per_seed if r["method"]=="curriculum" and r["env_id"]==env_id}
            seeds = sorted(b.keys() & c.keys())
            if seeds:
                diffs = [c[s]-b[s] for s in seeds]
                lo, hi = bootstrap(diffs, rng)
                paired.append(dict(env_id=env_id, metric=metric, n_pairs=len(seeds),
                    curriculum_minus_baseline=float(np.mean(diffs)), bootstrap95_low=lo, bootstrap95_high=hi))
    write_csv(out / "paired_comparison.csv", paired)
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, runs in sorted(curves.items()):
        steps = [int(r["step"]) for r in runs[0]]
        if any([int(r["step"]) for r in run] != steps for run in runs):
            raise ValueError("Mismatched evaluation steps")
        values = np.array([[float(r["success_rate"]) for r in run] for run in runs])
        for values_seed in values:
            ax.plot(steps, values_seed, alpha=0.2, linewidth=0.8)
        line, = ax.plot(steps, values.mean(axis=0), label=f"{method} (n={len(runs)})")
        if len(runs)>1:
            std = values.std(axis=0, ddof=1)
            ax.fill_between(steps, np.clip(values.mean(axis=0)-std,0,1),
                np.clip(values.mean(axis=0)+std,0,1), color=line.get_color(), alpha=.15)
    ax.axvline(configs[0]["curriculum_steps"], color="gray", linestyle=":", label="Curriculum switch")
    ax.set(xlabel="Total training environment steps", ylabel="6x6 validation success rate",
           ylim=(-.02,1.02), title="Learning curves (mean +/- seed SD)" if formal else "SMOKE TEST - not scientific results")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    environments = sorted({r["env_id"] for r in per_seed})
    methods = sorted(curves)
    width = 0.7 / len(methods)
    for j, method in enumerate(methods):
        for i, env_id in enumerate(environments):
            values = [r["success_rate"] for r in per_seed
                      if r["method"] == method and r["env_id"] == env_id]
            x = i - 0.35 + width * (j + 0.5)
            mean = float(np.mean(values))
            ax.bar(x, mean, width=width, alpha=.6,
                   color=f"C{j}", label=method if i == 0 else None)
            ax.scatter(np.full(len(values), x), values, color=f"C{j}", edgecolors="black", zorder=3)
            std = float(np.std(values, ddof=1)) if len(values)>1 else 0
            if len(values)>1:
                ax.errorbar(x, mean, yerr=[[min(std,mean)],[min(std,1-mean)]],
                            color="black", capsize=4, fmt="none")
    ax.set_xticks(range(len(environments)), [e.replace("MiniGrid-DoorKey-", "") for e in environments])
    ax.set(ylabel="Final test success rate", ylim=(-.02,1.05),
           title="Final test (points: training seeds; bars: mean +/- SD)" if formal else "SMOKE TEST - not scientific results")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "final_success.png", dpi=180)
    plt.close(fig)
    write_json(out / "analysis_notes.json", dict(kind=configs[0].get("kind"),
        complete_seed_coverage=complete, coverage=coverage,
        uncertainty="Bootstrap over independent training seeds; paired bootstrap for method differences. With only 3 seeds, intervals are descriptive and unstable. No interval for n=1.",
        auc="Trapezoidal validation-success AUC / total training steps; includes initial step 0.",
        first_80_percent="See per_seed_summary.csv; null means threshold not reached; resolution is evaluation interval."))
    print(f"Saved tables and figures to {out}")

if __name__ == "__main__":
    main()
