# Replay after key pickup or door opening

The three arms are control (no replay), key and replay (after opening). Seeds 0, 1, 2, 12, 13 and 14 use prefix seed modulo 3. Each prefix trains 200k steps on 5×5 then 400k on 6×6. From 600k to 900k, the two replay arms restart 30% of eligible episodes from the latest matching state in each worker. The last 100k steps use ordinary starts.

Extract runs.zip in the repository root of a clean checkout. It contains the 3 input checkpoints, 18 final models, run counters, 5,400 test episodes and validation records. Six reused models for seeds 0–2 live under runs/postdoor_1m. sha256.json lists archive member hashes.

### Evaluate saved final policies

For the final report’s normal-start tests, use the [evaluation instructions and archive links on main](https://github.com/Oasis109/AIAA4220-P3-MiniGrid/blob/ebfa6dbbc8702485d99bd4cc61b1d2d76b22783a/README.md). From that checkout, run:

```bash
python evaluate_final.py data.zip runs.zip final-normal-start.csv
```

The evaluator loads the 21 saved policies and writes 4,200 normal-start episodes across 6×6 and 8×8. The six-seed 8×8 stage comparison accounts for 1,800 of these. Expected successes per 600 are 350 (control), 395 (key) and 418 (door replay). Holding-key and open-door diagnostic records are supplied in this archive's episode CSVs.

### Reproduce training

Use the clean training-worktree commands on main to extract just the three 600k prefixes for training. In that worktree, `python stage_comparison.py 12 key` trains the last 400k steps and evaluates the resulting policy. Outputs go to `runs/stage_comparison/<arm>/seed_<seed>/`. If a model already exists under `runs/postdoor_1m/<arm>/seed_<seed>/final_model.zip`, this historical script loads it instead. Its model lookup does not check for finals in `runs/stage_comparison`; running it against a full extracted archive can retrain and overwrite files there.

Run dense_prefix.py SEED for prefix seeds 0–2 and stage_validation.py SEED ARM for all 18 combinations, then plot_stage_dense.py. Validation uses 100 fixed 6×6 normal starts at 25k intervals. The merged validation_6x6.csv uses the dense prefix through 600k and continuation rows thereafter. Final policy weights were checked against the saved models.
