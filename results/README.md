# 实验数据与结果

本目录保存两轮已完成实验及 seed 2 诊断的快照。保留原始失败运行；修订结果不覆盖旧结果。每轮均为两种方法 × 三个种子 × 100 万训练步，最终各 1200 个测试回合。

| 目录 | 配置 | 内容 |
|---|---|---|
| original_entropy000/ | configs/formal.json；ent_coef=0 | 初始实验，含基线 seed 2 失败结果 |
| revised_entropy001/ | configs/formal_entropy001.json；ent_coef=0.01 | 唯一参数修订后的全部六次重训练 |
| diagnostics/seed2_check/ | 原始 seed 2 模型 | 配置、权重、确定性复评及随机采样诊断 |

每轮 `runs/` 中保留每种方法、每个种子的完整配置与运行元数据、环境快照、训练 Monitor、PPO 更新日志、逐回合验证/测试结果和训练指标。每轮 `analysis/` 包含汇总表、配对差值和图表；初始轮另有 seed 2 演示与轨迹。

正式实验的 18 份最终模型与 360 个检查点见[模型与检查点下载](https://github.com/Oasis109/AIAA4220-P3-MiniGrid/releases/tag/experiment-models-v1)。按轮次和方法分成六包，每包含种子 0、1、2。在仓库根目录解压可还原评估脚本使用的 runs/ 路径。model_index.json 列出每份权重的相对路径、方法、种子和 SHA256。`MANIFEST.json` 记录所复制文件的来源、字节数和 SHA256。复制内容保持原样，包括原始运行路径与当时的软件/源代码版本记录。

交错组的训练日志和配置见 interleaved_entropy001/runs/ 和 late_entropy001/runs/。20 节点泛化评估见 checkpoint_generalization/every_50k/。展示视频、图和四条逐步轨迹见 presentation_evidence/。

## 复算汇总图表

在仓库根目录安装环境后运行：

```bash
python analyze.py --runs results/original_entropy000/runs --output outputs/recomputed_original
python analyze.py --runs results/revised_entropy001/runs --output outputs/recomputed_revised
```

输出应与对应快照中的数值表一致。图像二进制可能因绘图库/字体不同而不同。AUC 均指 6×6 验证学习曲线；汇总脚本将训练级指标附在两种最终测试环境的行中，并不表示计算了 8×8 学习曲线。

## 最终测试成功率

| 配置 | 方法 | 6×6 seeds 0/1/2 | 6×6 均值 | 8×8 seeds 0/1/2 | 8×8 均值 |
|---|---|---|---:|---|---:|
| 原始 ent=0 | baseline | 97% / 99% / 0% | 65.33% | 54% / 69% / 0% | 41.00% |
| 原始 ent=0 | curriculum | 86% / 97% / 100% | 94.33% | 50% / 67% / 60% | 59.00% |
| 修订 ent=0.01 | baseline | 98% / 99% / 95% | 97.33% | 79% / 55% / 63% | 65.67% |
| 修订 ent=0.01 | curriculum | 99% / 99% / 97% | 98.33% | 85% / 78% / 60% | 74.33% |

修订实验中 6×6 验证归一化 AUC：baseline 0.8144，curriculum 0.8238。两者接近，不能宣称大幅加速。首次达到 80% 验证成功率：baseline 为 15/10/20 万步，curriculum 为 25/25/25 万步，也不支持本轮课程更早达到该阈值的结论。

修订后三个基线都学会任务。课程学习本轮平均提升为 6×6 +1 个百分点、8×8 +8.67 个百分点，但 8×8 配对差值区间包含 0，训练种子仅有三个，不能宣称普遍或显著改善。参数修订是查看旧实验后的探索性实验，沿用原测试集；不能冒充完全独立的新验证。只能比较同一熵配置内的基线与课程。

## 完整性与来源限制

初始训练发生在本地 Git 初始化之前，原始 metadata 的 Git commit 为 null，但保存了源文件哈希。修订训练 metadata 保存的 parent_git_commit 是当时已提交的仓库 HEAD，不等于全部工作文件都已在该提交中；修订配置与运行脚本当时尚未提交。以 metadata 的 source_sha256 及本数据快照为补充来源记录，不把后续上传提交误称为训练时完整提交。

诊断的 3 组随机采样重复只改变已训练模型的动作采样随机数，不是新增训练种子。`done` 在安装版本的环境中为无操作，不能将其次数解释为主动结束的回合数。
