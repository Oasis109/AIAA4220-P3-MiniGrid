"""Exact-budget PPO baseline/curriculum experiment. No rendering during training."""
import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
from common import (MinigridFeaturesExtractor, evaluate, load_config, make_env,
                    source_hashes, summarize, write_csv, write_json)

def validate(config):
    block = config["n_envs"] * config["ppo"]["n_steps"]
    for key in ("total_steps", "eval_interval", "curriculum_steps"):
        if config[key] <= 0 or config[key] % block:
            raise ValueError(f"{key} must be positive and divisible by rollout size {block}")
    if config["curriculum_steps"] >= config["total_steps"]:
        raise ValueError("curriculum_steps must be smaller than total_steps")
    if config["total_steps"] % config["eval_interval"] or config["curriculum_steps"] % config["eval_interval"]:
        raise ValueError("Training/switch boundaries must align with evaluation intervals")
    if block % config["ppo"]["batch_size"]:
        raise ValueError("batch_size must divide rollout size")
    if len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Training seeds must be distinct")
    for key in ("validation_episode_seeds", "test_episode_seeds"):
        if not config[key] or len(set(config[key])) != len(config[key]):
            raise ValueError(f"{key} must be nonempty and unique")
    if set(config["validation_episode_seeds"]) & set(config["test_episode_seeds"]):
        raise ValueError("Validation and final test seeds must be disjoint")

def build_vec(env_id, config, seed, monitor_dir):
    monitor_dir.mkdir(parents=True, exist_ok=True)
    env = DummyVecEnv([lambda i=i: Monitor(make_env(env_id), str(monitor_dir / str(i)))
                       for i in range(config["n_envs"])])
    env.seed(seed)
    return env

def run(config, method, seed, output, device):
    if method == "interleaved" and any(config[k] % (4 * config["eval_interval"])
            for k in ("total_steps", "curriculum_steps")):
        raise ValueError("Each of the four cycles must align with evaluation boundaries")
    late_switches = {}
    if method == "interleaved_late":
        easy, hard = config["curriculum_steps"], config["total_steps"] - config["curriculum_steps"]
        if easy % (4 * config["eval_interval"]) or hard % (8 * config["eval_interval"]):
            raise ValueError("Late schedule must align with evaluation boundaries")
        boundary = 0
        for weight in (1, 1, 2, 4):
            late_switches[boundary] = "MiniGrid-DoorKey-5x5-v0"
            boundary += easy // 4
            late_switches[boundary] = "MiniGrid-DoorKey-6x6-v0"
            boundary += weight * (hard // 8)
    directory = Path(output) / method / f"seed_{seed}"
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir()  # refuse overwrite, including unfinished runs
    torch.set_num_threads(config["torch_threads"])
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    metadata = dict(status="running", method=method, seed=seed, config=config,
        device=device, python=sys.version, platform=platform.platform(),
        processor=platform.processor(), machine=platform.machine(),
        torch_threads=torch.get_num_threads(), parent_git_commit=commit,
        source_sha256=source_hashes(),
        versions={p: importlib.metadata.version(p) for p in
                  ("minigrid", "gymnasium", "stable-baselines3", "torch", "numpy")})
    if torch.cuda.is_available():
        metadata["cuda_gpu"] = torch.cuda.get_device_name()
    write_json(directory / "metadata.json", metadata)
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (directory / "environment.freeze.txt").write_text(freeze)
    training_seconds, evaluation_seconds = 0.0, 0.0
    learning, raw = [], []
    env = None
    start = time.perf_counter()
    try:
        env_id = "MiniGrid-DoorKey-5x5-v0" if method in ("curriculum", "interleaved", "interleaved_late") else "MiniGrid-DoorKey-6x6-v0"
        env = build_vec(env_id, config, seed, directory / "monitor" / "initial")
        model = PPO("CnnPolicy", env, seed=seed, device=device, verbose=0,
            policy_kwargs=dict(features_extractor_class=MinigridFeaturesExtractor,
                features_extractor_kwargs=dict(features_dim=128), normalize_images=False),
            **config["ppo"])
        model.set_logger(configure(str(directory / "logs"), ["csv"]))
        metadata["resolved_device"] = str(model.device)
        for step in range(0, config["total_steps"] + 1, config["eval_interval"]):
            if step:
                t = time.perf_counter()
                model.learn(total_timesteps=config["eval_interval"], reset_num_timesteps=False)
                training_seconds += time.perf_counter() - t
                if model.num_timesteps != step:
                    raise RuntimeError(f"Budget mismatch: {model.num_timesteps} != {step}")
                model.save(directory / "checkpoints" / f"step_{step}.zip")
            t = time.perf_counter()
            episodes = evaluate(model, "MiniGrid-DoorKey-6x6-v0",
                config["validation_episode_seeds"], method, seed, step, "validation")
            evaluation_seconds += time.perf_counter() - t
            raw.extend(episodes)
            row = dict(method=method, train_seed=seed, step=step,
                **summarize(episodes), training_seconds=training_seconds,
                training_env=env_id)
            learning.append(row)
            write_csv(directory / "learning_curve.csv", learning)
            write_csv(directory / "validation_episodes.csv", raw)
            print(f"{method} seed={seed} step={step} success={row['success_rate']:.3f}", flush=True)
            next_env = late_switches.get(step, env_id)
            if method == "curriculum" and step == config["curriculum_steps"]:
                next_env = "MiniGrid-DoorKey-6x6-v0"
            if method == "interleaved" and step < config["total_steps"]:
                cycle = config["total_steps"] // 4
                easy = step % cycle < config["curriculum_steps"] // 4
                next_env = f"MiniGrid-DoorKey-{5 if easy else 6}x{5 if easy else 6}-v0"
            if next_env != env_id:
                old_env = env
                env_id = next_env
                phase_seed = seed if method == "curriculum" else seed + step
                phase_dir = "target" if method == "curriculum" else f"step_{step}"
                env = build_vec(env_id, config, phase_seed, directory / "monitor" / phase_dir)
                model.set_env(env)
                old_env.close()
        model.save(directory / "final_model.zip")
        final_rows = []
        t = time.perf_counter()
        for env_id in ("MiniGrid-DoorKey-6x6-v0", "MiniGrid-DoorKey-8x8-v0"):
            final_rows.extend(evaluate(model, env_id, config["test_episode_seeds"],
                method, seed, config["total_steps"], "test"))
        evaluation_seconds += time.perf_counter() - t
        write_csv(directory / "final_episodes.csv", final_rows)
        x = np.array([r["step"] for r in learning], dtype=float)
        y = np.array([r["success_rate"] for r in learning])
        reached = [r["step"] for r in learning if r["success_rate"] >= 0.8]
        write_json(directory / "training_metrics.json", dict(
            normalized_training_auc=float(np.trapezoid(y, x) / config["total_steps"]),
            first_80_percent_steps=reached[0] if reached else None,
            training_seconds=training_seconds, evaluation_seconds=evaluation_seconds,
            total_wall_seconds=time.perf_counter() - start))
        metadata.update(status="complete", actual_steps=model.num_timesteps)
        write_json(directory / "metadata.json", metadata)
    except BaseException as exc:
        metadata.update(status="failed", error=repr(exc))
        write_json(directory / "metadata.json", metadata)
        raise
    finally:
        if env is not None:
            env.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/formal.json")
    parser.add_argument("--method", choices=["baseline", "curriculum", "interleaved", "interleaved_late", "both"], default="both")
    parser.add_argument("--seed", type=int, help="Override configured seeds with one seed")
    parser.add_argument("--output", default="runs/formal")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps", "auto"])
    args = parser.parse_args()
    config = load_config(args.config)
    validate(config)
    methods = ["baseline", "curriculum"] if args.method == "both" else [args.method]
    seeds = config["seeds"] if args.seed is None else [args.seed]
    for method in methods:
        for seed in seeds:
            run(config, method, seed, args.output, args.device)

if __name__ == "__main__":
    main()
