"""Evaluate the report's archived final policies on the fixed normal-start test maps."""
import argparse
import csv
import io
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import torch
from stable_baselines3 import PPO

from common import make_env


STAGE_SEEDS = (0, 1, 2, 12, 13, 14)
MAPS = range(100000, 100100)
FIELDS = ("method", "seed", "size", "map", "win", "reward", "length", "key",
          "door", "first_open", "endpos", "unique_postdoor")


def final_models(original, stage):
    for seed in range(3):
        yield "direct", seed, original, f"runs/only6_1m/baseline_6x6/seed_{seed}/final_model.zip"
    for arm in ("control", "key", "replay"):
        for seed in STAGE_SEEDS:
            reused = arm in ("control", "replay") and seed in (0, 1, 2)
            group = "postdoor_1m" if reused else "stage_comparison"
            yield arm, seed, stage, f"runs/{group}/{arm}/seed_{seed}/final_model.zip"


def evaluate_maps(model, size):
    """Batch inference across layouts, ending each episode at its own terminal step."""
    with ExitStack() as stack:
        envs, observations, doors = {}, {}, {}
        for layout in MAPS:
            env = make_env(f"MiniGrid-DoorKey-{size}x{size}-v0")
            stack.callback(env.close)
            envs[layout] = env
            observations[layout], _ = env.reset(seed=layout)
            doors[layout] = next(obj for obj in env.unwrapped.grid.grid if obj and obj.type == "door")

        picked_up = set()
        first_open, positions = {}, {}
        step = 0
        while observations:
            step += 1
            layouts = list(observations)
            actions, _ = model.predict(np.stack(list(observations.values())), deterministic=True)
            for layout, action in zip(layouts, actions):
                env = envs[layout]
                obs, reward, terminated, truncated, _ = env.step(int(action))
                position = tuple(map(int, env.unwrapped.agent_pos))
                if env.unwrapped.carrying is not None:
                    picked_up.add(layout)
                if doors[layout].is_open and layout not in first_open:
                    first_open[layout] = step
                    positions[layout] = set()
                if layout in first_open:
                    positions[layout].add(position)
                if terminated or truncated:
                    del observations[layout]
                    yield (layout, int(reward > 0), reward, step, int(layout in picked_up),
                           int(layout in first_open), first_open.get(layout, ""), position,
                           len(positions.get(layout, ())))
                else:
                    observations[layout] = obs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_archive", type=Path, help="three_experiment_archive/data.zip")
    parser.add_argument("stage_archive", type=Path, help="stage_comparison/runs.zip")
    parser.add_argument("output_csv", type=Path, help="new episode CSV; its parent directory must exist")
    args = parser.parse_args()
    if args.output_csv.exists():
        parser.error(f"output already exists: {args.output_csv}")

    torch.set_num_threads(1)
    with ExitStack() as stack:
        original = stack.enter_context(ZipFile(args.original_archive))
        stage = stack.enter_context(ZipFile(args.stage_archive))
        models = list(final_models(original, stage))
        for _, _, archive, member in models:
            archive.getinfo(member)
        tmp = NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                 dir=args.output_csv.parent, delete=False)
        stack.callback(Path(tmp.name).unlink, missing_ok=True)
        totals = {}
        with tmp:
            writer = csv.writer(tmp)
            writer.writerow(FIELDS)
            for method, seed, archive, member in models:
                model = PPO.load(io.BytesIO(archive.read(member)), device="cpu")
                for size in (6, 8):
                    wins = 0
                    for episode in evaluate_maps(model, size):
                        writer.writerow((method, seed, size, *episode))
                        wins += episode[1]
                    counts = totals.setdefault((method, size), [])
                    counts.append(wins)
                    print(f"{method} seed {seed} {size}x{size}: {wins}/{len(MAPS)}", flush=True)
        # Publish only the completed file; concurrent runs cannot replace one another.
        os.link(tmp.name, args.output_csv)
    for (method, size), counts in totals.items():
        wins, episodes = sum(counts), len(counts) * len(MAPS)
        print(f"{method} {size}x{size}: {wins}/{episodes} ({100 * wins / episodes:.2f}%)")


if __name__ == "__main__":
    main()
