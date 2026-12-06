# Three DoorKey experiments

Download data.zip for all locally saved run files of these three groups, including the 27 final PPO models, episode-level evaluations, training counters and available monitor logs. manifest.json lists SHA-256 checksums for individual archive members. summary.csv gives successes and episode counts by model, map size and starting state.

| Group | Run directories in archive | Training |
|---|---|---|
| pure6 | runs/only6_1m/baseline_6x6 | Seeds 0–2, 1M steps on 6×6 from scratch. |
| control | runs/postdoor_1m/control | Continuation seeds 0–11, normal starts throughout. |
| replay30 | runs/postdoor_1m/replay | Continuation seeds 0–11, 30% eligible post-opening starts during steps 600k–900k, then normal starts. |

The last two groups share three 600k checkpoints (200k on 5×5 then 400k on 6×6). Each arm continues training on 6×6 for 400k steps. For continuation seed s, prefix seed is s modulo 3. The archive includes the exact input ZIPs from runs/formal_567, their run metadata and environment snapshots. These are shared inputs; the three prefixes are not twelve independent initial models.

Each available test condition uses deterministic actions on map seeds 100000–100099. postdoor=False is the complete task; True starts with the key and an open door. Pure6 was evaluated only on 8×8; both continuation arms have 6×6 and 8×8 evaluations. Compare seeds 0–2 across all three groups or seeds 0–11 between the two continuation arms. Source_snapshot files are the local scripts at packaging time; the parameterized replay script defaults to the original 30% setting.
