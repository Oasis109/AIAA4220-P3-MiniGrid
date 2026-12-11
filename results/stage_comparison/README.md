# Replay after key pickup or door opening

The three arms are control (no replay), key and replay (after opening). Seeds 0, 1, 2, 12, 13 and 14 use prefix seed modulo 3. Each prefix trains 200k steps on 5×5 then 400k on 6×6. From 600k to 900k, the two replay arms restart 30% of eligible episodes from the latest matching state in each worker. The last 100k steps use ordinary starts.

Extract runs.zip in the repository root of a clean checkout. It contains the 3 input checkpoints, 18 final models, run counters, 5,400 test episodes and validation records. Six reused models for seeds 0–2 live under runs/postdoor_1m. sha256.json lists archive member hashes.

For each seed and arm, stage_comparison.py SEED ARM runs the test protocol. Use a fresh output directory for retraining as the script writes into runs/stage_comparison. The 8×8 tests use map seeds 100000–100099 for normal, held-key and open-door starts. Normal-start totals are 350/600, 395/600 and 418/600 respectively.

Run dense_prefix.py SEED for prefix seeds 0–2 and stage_validation.py SEED ARM for all 18 combinations, then plot_stage_dense.py. Validation uses 100 fixed 6×6 normal starts at 25k intervals. The merged validation_6x6.csv uses the dense prefix through 600k and continuation rows thereafter. Final policy weights were checked against the saved models.
