"""Recreate English-language exhibits from four archived final policies."""
import csv
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from common import make_env

FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
NAVY = "#14283c"
TEAL = "#126b60"
RUST = "#9c4837"
def label(img, xy, text, size=24, color=NAVY):
    ImageDraw.Draw(img).text(xy, text, font=ImageFont.truetype(FONT, size), fill=color)

def replay(folder, method, seed, size, episode):
    name = f"{size}x{size}_{method}"
    path = Path("runs") / folder / method / f"seed_{seed}"
    model = PPO.load(ROOT / path / "final_model.zip", device="cpu")
    env_id = f"MiniGrid-DoorKey-{size}x{size}-v0"
    env = make_env(env_id, render=True)
    obs, _ = env.reset(seed=episode)
    u = env.unwrapped
    objects = {obj.type: (x, y) for x in range(size) for y in range(size)
               if (obj := u.grid.get(x,y)) and obj.type in ("door","key","goal")}
    start = tuple(map(int,u.agent_pos))
    door = u.grid.get(*objects["door"])
    # Save the first demonstration steps and the actual terminal state for the edited clip.
    frames = {0: Image.fromarray(env.render())}
    rows = []
    total = 0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        before = list(map(int,u.agent_pos))
        obs, reward, terminated, truncated, _ = env.step(int(action))
        total += reward
        step = len(rows)+1
        rows.append(dict(step=step, action=u.actions(int(action)).name, position_before=before,
                         position_after=list(map(int,u.agent_pos)), direction=int(u.agent_dir),
                         carrying_key=bool(u.carrying and u.carrying.type=="key"),
                         door_open=bool(door.is_open), reward=float(reward)))
        if step <= 50 or terminated or truncated:
            frames[step] = Image.fromarray(env.render())
        if terminated or truncated:
            break
    env.close()
    with (ROOT/path/"final_episodes.csv").open() as stream:
        expected = next(r for r in csv.DictReader(stream) if r["env_id"]==env_id and int(r["episode_seed"])==episode)
    assert int(expected["length"])==step and float(expected["episode_return"])==total and int(expected["success"])==int(total>0)
    data=dict(method=method,model=str(path/"final_model.zip"),train_seed=seed,episode_seed=episode,
              env_id=env_id,steps=step,success=total>0,episode_return=float(total),terminated=bool(terminated),
              truncated=bool(truncated),start=start,objects=objects,trajectory=rows)
    (OUT/f"{name}.json").write_text(json.dumps(data, indent=1))
    return data,frames

def panel(pair, t, final=False):
    img = Image.new("RGB",(1120,680),"#f8faf9")
    first=pair[0][0]
    size=first["env_id"].split("-")[2]
    label(img,(40,24),f"DoorKey {size}   |   Same map, two final policies",38)
    label(img,(40,84),f"Training seed {first['train_seed']}    /    Map {first['episode_seed']}    /    "+("Terminal states (time jump)" if final else "Synchronized environment steps"),23)
    for j,(d,frames) in enumerate(pair):
        x=46+550*j
        step=d["steps"] if final else min(t,d["steps"])
        label(img,(x,143),d["method"].replace("_"," ").title(),32)
        tile=frames[step].resize((320,320),Image.Resampling.NEAREST)
        img.paste(tile,(x,200))
        label(img,(x,540),f"Step {step} of {d['steps']}",24)
        row=d["trajectory"][step-1] if step else {}
        key="carried" if row.get("carrying_key") else "not carried"
        label(img,(x,580),f"Key: {key}    Door: "+("open" if row.get("door_open") else "closed"),22)
        if step==d["steps"]:
            label(img,(x,623),"GOAL REACHED" if d["success"] else "TIME LIMIT REACHED",24,TEAL if d["success"] else RUST)
    return img

def main():
    torch.set_num_threads(1)
    pairs=[[replay("formal",m,2,6,100000) for m in ("baseline","curriculum")],
           [replay(f,m,0,8,100002) for f,m in (("retrain_entropy001","curriculum"),("interleaved_entropy001","interleaved"))]]
    d,frames=pairs[1][0]
    img=Image.new("RGB",(1120,680),"#f8faf9")
    label(img,(40,28),"DoorKey   |   Unlock the door and reach the goal",37)
    tile=frames[0].resize((448,448),Image.Resampling.NEAREST)
    img.paste(tile,(48,138))
    label(img,(48,609),"8×8 test map 100002  ·  initial state",23)
    label(img,(540,137),"Reading the map",30)
    for i,(name,pos) in enumerate([("Agent (red triangle)",d["start"]),*[(k.title(),v) for k,v in d["objects"].items()]]):
        label(img,(540,201+52*i),f"{name}   ({pos[0]}, {pos[1]})",26)
    label(img,(540,436),"Coordinates start at the top-left (0, 0).",23)
    label(img,(540,491),"The agent receives a 7×7 local view.",23)
    label(img,(540,530),"The full map is shown for the audience.",23)
    img.save(OUT/"task.png")
    with imageio.get_writer(OUT/"behavior.mp4",fps=10,macro_block_size=1) as video:
        for pair in pairs:
            # 4 seconds initial state, 12 seconds ordinary playback, 5 seconds final state.
            terminal=panel(pair,0,True)
            size=pair[0][0]["env_id"].split("-")[2]
            terminal.save(OUT/f"{size}_outcomes.png")
            for frame in range(210):
                step=max(0,(frame-40)//3+1)
                img=terminal if frame>=160 else panel(pair,step)
                video.append_data(np.asarray(img))
if __name__=="__main__":
    main()
