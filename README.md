# AIAA4220-P3-MiniGrid

## Code and data for the final report

| Report component | Archived code and data |
|---|---|
| Direct PPO baseline (3 seeds) | [Baseline models and episode records, commit `2e6be65`](https://github.com/Oasis109/AIAA4220-P3-MiniGrid/tree/2e6be6574594fda2b74a1b23e099d65c51402fb2/results/three_experiment_archive) |
| No replay, replay after key pickup, and replay after door opening (6 seeds each) | [Replay experiment archive and validation curves, commit `c4eebf1`](https://github.com/Oasis109/AIAA4220-P3-MiniGrid/tree/c4eebf15f3c90fe49f0042e65e0b5b125b9155b0/results/stage_comparison) |

The reported experiments used MiniGrid 3.1.0 and Stable-Baselines3 2.7.1. To reproduce the final 6×6 and 8×8 normal-start results from the saved models, follow the [evaluation instructions](#evaluate-final-models).

## Final report experiments · 最终报告实验

报告比较三种晚期训练设置：普通起点（No replay）、拿钥匙后 replay、开门后 replay。每个策略的训练预算为 100 万环境步。报告以 6×6 完整任务成功率为课程主指标，以 8×8 正常起点成功率衡量零样本迁移。[固定版本的实验归档与验证曲线](https://github.com/Oasis109/AIAA4220-P3-MiniGrid/tree/c4eebf15f3c90fe49f0042e65e0b5b125b9155b0/results/stage_comparison)

| 训练设置 | 6×6 最终测试 | 8×8 最终测试 |
|---|---:|---:|
| No replay | 572/600（95.33%） | 350/600（58.33%） |
| Replay after key pickup | 582/600（97.00%） | 395/600（65.83%） |
| Replay after door opening | 572/600（95.33%） | 418/600（69.67%） |

每组使用训练 seed 0、1、2、12、13、14，各测试相同的 100 张地图（地图 seed 100000–100099）。三个早期训练前缀分别由 0/12、1/13、2/14 共享。旧实验的 0–2 已计入这六个 seed，每个方法与 seed 的组合只计一次。Direct PPO 单列为三个 seed 的复现基线。下方历史实验中的 74.33% 对应另一批标准课程模型。

<a id="evaluate-final-models"></a>

### 从保存的模型复核成绩（仅评估）

在本页所在的 `main` 仓库根目录，按下方“环境安装”准备依赖。下载[原实验 data.zip](https://github.com/Oasis109/AIAA4220-P3-MiniGrid/blob/2e6be6574594fda2b74a1b23e099d65c51402fb2/results/three_experiment_archive/data.zip) 和[阶段实验 runs.zip](https://github.com/Oasis109/AIAA4220-P3-MiniGrid/blob/c4eebf15f3c90fe49f0042e65e0b5b125b9155b0/results/stage_comparison/runs.zip)（在 GitHub 文件页选择 **Download raw file**），放在仓库根目录，保留压缩格式。

```bash
python evaluate_final.py data.zip runs.zip final-normal-start.csv
```

程序用 CPU 加载 3 个 Direct PPO 和 18 个阶段实验最终模型，在 6×6 和 8×8 上执行确定性策略，逐 seed 显示结果，并汇总上表。输出 CSV 共 4,200 个正常起点回合，包含方法、seed、地图、成功标记、回报、步数和任务阶段。输出文件需使用新文件名。持钥匙和开门起点诊断的原始记录已包含在阶段实验归档中。

### 复现阶段训练

以下示例从归档的 60 万步前缀训练到 100 万步，运行拿钥匙后 replay 的 seed 12。先从 **main 仓库根目录**执行，使用新的工作目录，并只提取三个前缀文件，使训练输入与已保存的最终模型分开。

```bash
git fetch origin feature/postdoor-curriculum
git worktree add --detach ../minigrid-stage-training c4eebf15f3c90fe49f0042e65e0b5b125b9155b0
unzip runs.zip 'runs/formal_567/*/seed_*/checkpoints/step_600000.zip' -d ../minigrid-stage-training
cd ../minigrid-stage-training
python stage_comparison.py 12 key
```

训练脚本接受 `control`、`key`、`replay` 三种方法。它会写入 `runs/stage_comparison/<方法>/seed_<编号>/`。若工作目录中已有 `runs/postdoor_1m/<方法>/seed_<编号>/final_model.zip`，脚本会改为加载该模型。复核已有结果请使用上方的 `evaluate_final.py`。

## 历史实验：Direct PPO 与标准课程

MiniGrid DoorKey：PPO 与课程学习

AIAA4220 期末仿真项目。研究问题：**在总计 100 万训练环境步的预算下，先在 5×5 上学习，能否改善 6×6 的学习效率与 8×8 的零样本泛化？**

2026-11-12 已在本机完成两种方法各 3 个种子的正式实验，结果说明见 `docs/VERIFICATION.md`。原始评估数据、训练日志和图表已上传至 `results/`，18 份最终模型与 360 个检查点见[模型与检查点下载](https://github.com/Oasis109/AIAA4220-P3-MiniGrid/releases/tag/experiment-models-v1)。

## 已完成实验与数据

两轮正式实验均已完成，数据、图表和解释见 [results/README.md](results/README.md)。修订轮唯一改变为 `ent_coef=0.01`，两种方法使用相同配置；原始轮全部保留。

修订轮平均最终成功率：6×6 基线 97.33%、课程 98.33%；8×8 基线 65.67%、课程 74.33%。两种方法的学习速度未见明显差异。

运行修订实验：`python run_retraining.py`（全部六次、最多同时两次）；也可用 `python train.py --config configs/formal_entropy001.json --output runs/new_entropy001` 在新目录运行。原 `configs/formal.json` 保持不变，用于复现初始轮。

## 1. 环境安装

需要 Python 3.10–3.13，建议 Python 3.12。进入本目录后：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

项目默认使用 CPU 和一个 PyTorch 线程。Linux/NVIDIA 环境可传入 `--device cuda`。

`requirements.txt` 列出固定版本的直接依赖，`requirements-lock-macos-arm64.txt` 记录 macOS ARM64 的完整依赖。每次实验自动保存环境快照。

## 2. 先检查整个流程

```bash
python -m unittest discover -s tests -v
python train.py --config configs/smoke.json --output runs/smoke
python analyze.py --runs runs/smoke --output outputs/smoke
```

短流程使用 1 个种子，每种方法训练 64 步，每个环境评估 2 个回合。重复运行时使用新的输出目录，例如 `runs/smoke_2`。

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

分别运行时，将 `--seed` 改为 1、2 即可完成其余种子。中断后在新的输出根目录重新运行，原目录保留训练日志。

| 内容 | Baseline | Curriculum |
|---|---|---|
| 训练环境 | 6×6，100 万步 | 5×5，20 万步 → 6×6，80 万步 |
| 总预算 | 每个种子 100 万步 | 每个种子 100 万步 |
| 算法与网络 | SB3 PPO + 官方教程 CNN，128 维特征 | 完全相同，切换时保留网络及优化器 |
| 观测 | ImgObsWrapper，局部 7×7 符号图像 | 相同 |
| 验证 | 每 5 万步，固定 100 回合的 6×6 | 相同 |
| 最终测试 | 最后一个模型；6×6、8×8 各 100 回合 | 相同，不在 8×8 训练 |

CNN 架构、128 维特征和图像预处理沿用官方教程。项目通过 `DummyVecEnv` 在同一进程中运行 4 个环境，每个环境采集 250 步，每个 rollout 共 1,000 步，`batch_size=250`。这样每 5 万步的验证和 20 万步的环境切换都落在完整 rollout 的边界上。

## 4. 输出文件

每个 `runs/<experiment>/<method>/seed_<n>/` 包含：

- `metadata.json`：完整配置、软件版本、设备、源文件 SHA256、可获取时的上级仓库 commit、完成状态。
- `environment.freeze.txt`：本次运行实际安装的依赖。
- `monitor/`、`logs/`：训练回合和 PPO 更新日志。
- `checkpoints/step_*.zip`、`final_model.zip`：每 5 万步和最终模型。
- `validation_episodes.csv`、`learning_curve.csv`：逐回合验证数据与学习曲线数据。
- `final_episodes.csv`：最终 6×6、8×8 逐回合测试数据。
- `training_metrics.json`：归一化 AUC、首次达到 80% 的检查点、耗时。

`outputs/<experiment>/` 包含逐种子汇总、跨种子均值/标准差/bootstrap 区间、按种子配对的改进差值、学习曲线图和统计方法说明。正式汇总要求两种方法均具有全部配置种子。

两种方法使用相同的地图种子。学习曲线使用验证地图 10000–10099，最后一个模型在测试地图 100000–100099 上评估。

## 来源

- 课程要求：上一级的 `AIAA4220_Final_Simulation_Project_Handbook.docx.pdf`，第 3–4 页。
- MiniGrid 官方训练教程：https://minigrid.farama.org/content/training/
- CNN 原始实现归属及许可说明见 `docs/SOURCES.md`。
- DoorKey：https://minigrid.farama.org/main/environments/minigrid/DoorKeyEnv/
- SB3 PPO：https://stable-baselines3.readthedocs.io/en/stable/modules/ppo.html
