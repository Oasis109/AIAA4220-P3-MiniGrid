"""Record an explicitly selected episode; save full decision trajectory."""
import argparse
from pathlib import Path
import imageio.v2 as imageio
import torch
from stable_baselines3 import PPO
from common import make_env, write_json

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--env-id", default="MiniGrid-DoorKey-6x6-v0")
    p.add_argument("--episode-seed", type=int, required=True)
    p.add_argument("--output", required=True, help="MP4 filename")
    p.add_argument("--fps", type=int, default=10)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists() or output.with_suffix(".json").exists():
        p.error("Output exists; choose another filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    model = PPO.load(args.model, device="cpu")
    env = make_env(args.env_id, render=True)
    trajectory = []
    total = 0.0
    try:
        obs, _ = env.reset(seed=args.episode_seed)
        with imageio.get_writer(output, fps=args.fps, macro_block_size=1) as writer:
            writer.append_data(env.render())
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                position = [int(x) for x in env.unwrapped.agent_pos]
                direction = int(env.unwrapped.agent_dir)
                obs, reward, terminated, truncated, _ = env.step(int(action))
                total += float(reward)
                trajectory.append(dict(step=len(trajectory), action=int(action),
                    position_before=position, direction_before=direction,
                    position_after=[int(x) for x in env.unwrapped.agent_pos], reward=float(reward)))
                writer.append_data(env.render())
                done = terminated or truncated
    finally:
        env.close()
    write_json(output.with_suffix(".json"), dict(env_id=args.env_id,
        episode_seed=args.episode_seed, model=str(Path(args.model).resolve()),
        success=total>0, episode_return=total, steps=len(trajectory), trajectory=trajectory))
    print(f"Saved {output}: success={total>0}, steps={len(trajectory)}")

if __name__ == "__main__":
    main()
