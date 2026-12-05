# AIAA4220-P3-MiniGrid

MiniGrid DoorKey：PPO 与课程学习

AIAA4220 期末仿真项目。研究问题：**在总计 100 万训练环境步的预算下，先在 5×5 上学习，能否改善 6×6 的学习效率与 8×8 的零样本泛化？**

本项目包含可运行的实验流程。2026-11-12 已在本机完成两种方法各 3 个种子的正式实验，结果说明见 `docs/VERIFICATION.md`。原始评估数据、训练日志和图表已上传至 `results/`，18 份最终模型与 360 个检查点见[模型与检查点下载](https://github.com/Oasis109/AIAA4220-P3-MiniGrid/releases/tag/experiment-models-v1)。`smoke` 输出仅用于检查程序，不可作为课程实验结论。

## 已完成实验与数据

两轮正式实验均已完成，数据、图表和解释见 [results/README.md](results/README.md)。修订轮唯一改变为 `ent_coef=0.01`，两种方法使用相同配置；原始轮全部保留。

修订轮平均最终成功率：6×6 基线 97.33%、课程 98.33%；8×8 基线 65.67%、课程 74.33%。三个种子不足以确立普遍优势。课程没有显示明显的学习速度优势，不应沿用旧结果中的大幅提升叙述。

运行修订实验：`python run_retraining.py`（全部六次、最多同时两次）；也可用 `python train.py --config configs/formal_entropy001.json --output runs/new_entropy001` 在新目录运行。原 `configs/formal.json` 保持不变，用于复现初始轮。

## 1. 环境安装

需要 Python 3.10–3.13，建议 Python 3.12。进入本目录后：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

如果当前目录已由 Codex 安装 `.venv`，直接激活即可；从 GitHub 克隆后需要重新创建虚拟环境。项目默认 CPU，每次运行只用一个 PyTorch 线程，适合先在笔记本试跑。Linux/NVIDIA 可传 `--device cuda`，但先测吞吐量再决定；MPS 也应先做兼容性验证。

`requirements.txt` 固定直接依赖；`requirements-lock-macos-arm64.txt`（如果存在）记录本机完整依赖。其他平台使用 requirements.txt 安装，并保存自己的 pip freeze，不要盲用 Mac 的平台锁文件。每次实验还会自动保存完整环境快照。

## 2. 先检查整个流程

```bash
python -m unittest discover -s tests -v
python train.py --config configs/smoke.json --output runs/smoke
python analyze.py --runs runs/smoke --output outputs/smoke
```

短流程只训练每种方法 64 步，单种子，每个环境评估两回合。零成功率正常，主要检查观测、训练、切换环境、保存、重新加载、评估、统计和出图是否正常。脚本拒绝覆盖已有实验目录；重跑请用 `runs/smoke_2` 等新目录。

## 3. 正式实验

```bash
python train.py --config configs/formal.json --output runs/formal
python analyze.py --runs runs/formal --output outputs/formal
```

默认依次运行 baseline/curriculum × seeds 0,1,2，共 6 次训练，合计 **600 万训练环境步**，另有评估开销。也可分别运行：

```bash
python train.py --config configs/formal.json --method baseline --seed 0 --output runs/formal
python train.py --config configs/formal.json --method curriculum --seed 0 --output runs/formal
```

剩余种子用 1、2。不要在已有 `seed_0` 后直接运行默认全量命令；目录保护会阻止覆盖。当前不支持中断续训；失败目录保留供排查，重新运行请选择新输出根目录。

| 内容 | Baseline | Curriculum |
|---|---|---|
| 训练环境 | 6×6，100 万步 | 5×5，20 万步 → 6×6，80 万步 |
| 总预算 | 每个种子 100 万步 | 每个种子 100 万步 |
| 算法与网络 | SB3 PPO + 官方教程 CNN，128 维特征 | 完全相同，切换时保留网络及优化器 |
| 观测 | ImgObsWrapper，局部 7×7 符号图像 | 相同 |
| 验证 | 每 5 万步，固定 100 回合的 6×6 | 相同 |
| 最终测试 | 最后一个模型；6×6、8×8 各 100 回合 | 相同，不在 8×8 训练 |

为保证准确预算，本项目显式选用 4 个环境、每个 rollout 250 步、batch_size=250，使 rollout 总步数 1000 整除 5 万、20 万、100 万。其他 PPO 参数见配置。**这不是声称教程提供了完整 DoorKey 最优超参数**；CNN 架构、128 维特征及不归一化图像来自官方教程，rollout/batch 配置是本项目为对齐预算作出的选择，需在报告说明。

`DummyVecEnv` 在同一进程中推进 4 个环境，不是 4 个 CPU 进程。增加并行数会改变 rollout 大小；修改前应重新检查预算、batch 和对照公平性。

## 4. 重新评估与录像

```bash
python evaluate.py --model runs/formal/baseline/seed_0/final_model.zip --config configs/formal.json --output outputs/recheck_baseline_seed0.csv
python record_video.py --model runs/formal/curriculum/seed_0/final_model.zip --episode-seed 100000 --output outputs/videos/episode_100000.mp4
```

8×8 录像增加 `--env-id MiniGrid-DoorKey-8x8-v0`。从最终结果 CSV 按 success=1/0 选择案例，分别保存至少两条成功、两条失败的轨迹与视频；若不存在足够案例，说明真实情况，不能伪造。录像同时生成 JSON，包含动作、位置、方向和奖励。

单回合录像时长取决于步数，不保证 30–60 秒。课程最终演示需另外剪辑为 30–60 秒，可组合典型成功和失败片段，并标注方法、种子、环境、是否成功。

## 5. 输出文件

每个 `runs/<experiment>/<method>/seed_<n>/` 包含：

- `metadata.json`：完整配置、软件版本、设备、源文件 SHA256、可获取时的上级仓库 commit、完成状态。
- `environment.freeze.txt`：本次运行实际安装的依赖。
- `monitor/`、`logs/`：训练回合和 PPO 更新日志。
- `checkpoints/step_*.zip`、`final_model.zip`：每 5 万步和最终模型。
- `validation_episodes.csv`、`learning_curve.csv`：逐回合验证数据与学习曲线数据。
- `final_episodes.csv`：最终 6×6、8×8 逐回合测试数据。
- `training_metrics.json`：归一化 AUC、首次达到 80% 的检查点、耗时。

`outputs/<experiment>/` 包含逐种子汇总、跨种子均值/标准差/bootstrap 区间、按种子配对的改进差值、学习曲线图和统计方法说明。正式汇总要求两种方法均具有全部配置种子。

训练用验证种子为 10000–10099，最终测试种子为 100000–100099。两种方法使用同一列表。验证用于学习曲线，最终测试只评估最后模型；**不要用最终测试结果选择课程比例或超参数**。需要调参时另建开发配置，并在正式实验前冻结。

## 6. 项目完成前还需做的事

1. 先进行开发试跑，确认基线能学到任务；任何修改同时应用于两种方法，并记录原因。
2. 冻结配置、环境版本和代码；记录 CPU 型号、内存等实际硬件（自动信息不完整时人工补充）。
3. 运行全部 6 次正式实验，保留原始文件，不只选择最佳种子。
4. 检查成功/失败轨迹，制作演示和结果图，按证据撰写结论。
5. 完成最多 6 页正文的报告、幻灯片、团队贡献及 AI 使用披露。

默认 20万/80万课程比例是预设实验方案，不保证超过基线。三种子区间仅作描述，样本少，不能夸大显著性。

## 来源

- 课程要求：上一级的 `AIAA4220_Final_Simulation_Project_Handbook.docx.pdf`，第 3–4 页。
- MiniGrid 官方训练教程：https://minigrid.farama.org/content/training/
- CNN 原始实现归属及许可说明见 `docs/SOURCES.md`。
- DoorKey：https://minigrid.farama.org/main/environments/minigrid/DoorKeyEnv/
- SB3 PPO：https://stable-baselines3.readthedocs.io/en/stable/modules/ppo.html

## Post-opening curriculum experiment

Each arm shares the same 600k-step PPO checkpoint (200k steps on 5x5, then 400k on 6x6). Both continue for 400k steps on 6x6. During the first 300k continuation steps, each replay worker starts 30% of eligible episodes from its most recent genuine door-opening state. The final 100k steps use ordinary starts for new episodes. The control uses ordinary starts throughout.

Generate a compatible checkpoint using the existing curriculum trainer, then run both arms with the same file. Example for seed 0 (repeat with seeds 1 and 2):

```sh
python train.py --config configs/formal_entropy001.json --method curriculum --seed 0 --output runs/shared_prefix
python postdoor_1m.py 0 control --checkpoint runs/shared_prefix/curriculum/seed_0/checkpoints/step_600000.zip
python postdoor_1m.py 0 replay --checkpoint runs/shared_prefix/curriculum/seed_0/checkpoints/step_600000.zip
```

Each arm writes the model, replay counts and per-episode 6x6 and 8x8 evaluations under `runs/postdoor_1m/`. In the three-seed paired experiment, 8x8 full-task successes were 162/300 (control) and 213/300 (replay). From matched open-door starts, successes were 240/300 and 265/300 respectively.
