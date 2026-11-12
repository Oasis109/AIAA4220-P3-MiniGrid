# Sources and attribution

- Farama Foundation, MiniGrid training tutorial: https://minigrid.farama.org/content/training/
- Farama Foundation, MiniGrid repository: https://github.com/Farama-Foundation/Minigrid
- MiniGrid license: https://github.com/Farama-Foundation/Minigrid/blob/master/LICENSE
- Tutorial credits the CNN architecture to Lucas Willems' rl-starter-files: https://github.com/lcswillems/rl-starter-files
- Stable-Baselines3 PPO: https://stable-baselines3.readthedocs.io/en/stable/modules/ppo.html
- Stable-Baselines3 repository: https://github.com/DLR-RM/stable-baselines3

`common.MinigridFeaturesExtractor` adapts the custom feature extractor shown in the official MiniGrid training tutorial. The three 2×2 convolution layers (16/32/64 channels), ReLU activations, and 128-dimensional feature projection follow that tutorial. `normalize_images=False` also follows it because observations are symbolic encodings, not RGB intensities. An explicit channels-first wrapper preserves those encodings.

Other experiment orchestration, exact-budget validation, CSV evaluation, analysis, and video scripts were prepared with Codex assistance. Team members must review and understand them, verify the experiment, cite the upstream libraries/tutorial, and disclose substantive AI assistance in the final submission. This note is a starting record, not a substitute for the team's final disclosure or contribution statement.
