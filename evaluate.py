"""Re-evaluate a checkpoint on the frozen final test list."""
import argparse
from pathlib import Path
import torch
from stable_baselines3 import PPO
from common import evaluate, load_config, summarize, write_csv

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--config", default="configs/formal.json")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    destination = Path(args.output)
    if destination.exists():
        p.error("Output exists; choose a new filename")
    config = load_config(args.config)
    torch.set_num_threads(config["torch_threads"])
    model_dir = Path(args.model).parent
    metadata_path = model_dir / "metadata.json"
    if not metadata_path.exists():
        metadata_path = model_dir.parent / "metadata.json"
    metadata = load_config(metadata_path)
    model = PPO.load(args.model, device="cpu")
    rows = []
    for env_id in ("MiniGrid-DoorKey-6x6-v0", "MiniGrid-DoorKey-8x8-v0"):
        episodes = evaluate(model, env_id, config["test_episode_seeds"],
            metadata["method"], metadata["seed"], model.num_timesteps, "test")
        rows.extend(episodes)
        print(env_id, summarize(episodes))
    write_csv(destination, rows)

if __name__ == "__main__":
    main()
