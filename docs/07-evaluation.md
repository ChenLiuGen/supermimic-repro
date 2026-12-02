# 07 · 评测：Appendix-F、复现表与失败分析

> **一句话**：评测不是「看视频觉得像」，而是固定协议、固定 clip 列表、固定失败定义，输出可比较的归一化回报和分项指标。
> 本文给协议、命令、主表、分项、失败分析和「为什么不能直接和论文比」。

---

## 1. 协议（论文 Appendix F）

| 项 | 设定 |
|---|---|
| 播放方式 | 每条 clip 从**第一帧**开始，整条确定性播放 |
| 策略 | 确定性（无动作噪声） |
| 观测 | 无噪声、无历史 reset 噪声 |
| 域随机化 | 关闭；脚底摩擦固定 1.0；无 encoder bias / 质心偏移 |
| 终止 | 训练同款：骨盆高度偏离参考 >0.25m 或倾斜 >0.8rad；`clip_end` 为超时 |
| 归一化回报 | `Σ 每步奖励 / (0.1 × 步数)`；0.1 = 最大单步奖励（dt×5） |
| 失败 | 终止在 clip 结束前触发（不算 `clip_end` 超时） |
| 评测粒度 | 每条 clip 独立；多个 env 并行跑不同 clip |

**分项奖励**（每步值，权重见 [02-paper-notes](02-paper-notes.md) §3.5）：

```text
motion_global_root_pos   0.5 · exp(−e_root_pos² / 0.3²)
motion_global_root_ori   0.5 · exp(−e_root_ori² / 0.4²)
motion_body_pos          1.0 · exp(−e_body_pos² / 0.3²)
motion_body_ori          1.0 · exp(−e_body_ori² / 0.4²)
motion_body_lin_vel      1.0 · exp(−e_lin_vel² / 1.0²)
motion_body_ang_vel      1.0 · exp(−e_ang_vel² / 3.14²)
action_rate_l2          −0.1 · ||a_t − a_{t−1}||²
joint_limit             −2.0 · 超限和
```

---

## 2. 跑评测

```bash
# LAFAN1 40 条
env -u PYTHONPATH uv run python scripts/eval_benchmark.py \
  --ckpt logs/lafan1_2h/ckpt_latest.pt \
  --npz-dir data/npz/lafan1 \
  --num-envs 40

# BONES 2000 条子集
env -u PYTHONPATH uv run python scripts/eval_benchmark.py \
  --ckpt logs/bones_seed_resume/ckpt_latest.pt \
  --npz-dir data/npz/bones_seed_g1 \
  --clip-list data/npz/bones_seed_g1/subset2000.txt \
  --num-envs 1024
```

输出：
- 终端：`clips | failed | mean norm return | step-weighted` + 分项 + 最差 10 条；
- JSON：`<ckpt 目录>/benchmark_<ckpt stem>.json`，含每条 clip 的 `frames/steps/norm_return/failed/fail_step/terms`。

**`--num-envs` 选择**：评测用 1024 环境可把 2000 条分两批跑完；12GB 卡建议 512–1024，避免 OOM。

---

## 3. 主结果

### 3.1 复现总表

| 实验 | 数据 | 硬件 | 观测 | 训练 | 归一化回报 | 失败 |
|---|---|---|---|---|---|---|
| 论文 Fig. 4a | LAFAN1 40 | 1×H100 | 论文 | 1.2 h | 0.82 | — |
| `e2` | LAFAN1 40 | 1×32GB | 论文 | 1.8 h | 0.56 | 9/40 |
| `e3` | LAFAN1 40 | 1×32GB | +anchor | 1.66 h | 0.824 | 5/40 |
| `e3` long | LAFAN1 40 | 1×32GB | +anchor | 3.3 h | **0.904** | 3/40 |
| `e5` | BONES 129.9k | 1×32GB | +anchor | 4.2 h | **0.934**（2k） | 6/2,000 |
| **12h** | BONES 142.2k | **1×12GB** | 论文 | 12 h | 0.8083（2k） | 111/2,000 |
| **24h** | BONES 142.2k | **1×12GB** | 论文 | 24 h | **0.8742**（2k） | 76/2,000 |
| 论文 Table A.8 | BONES 129.5k | 1×H100 | 论文 | 3 h | >0.90 | 25/129,514 |

> 32GB 的 `e3/e5` 是 anchor-relative 观测；12GB 的 12h/24h 是论文观测。两组不能混比。

### 3.2 12GB 主结果细节（24h 权重，2000 条固定子集）

```text
clips: 2000
failed: 76 (3.8%)
mean_norm_return: 0.8742
step_weighted_norm_return: 0.8756
std: 0.112
p5 / p50: 0.6676 / 0.9054
```

**逐项每步均值**：

| 项 | 值 | 满分（权重×1） | 占满分 |
|---|---|---|---|
| `motion_global_root_pos` | 0.00763 | 0.01 | 76.3% |
| `motion_global_root_ori` | 0.00781 | 0.01 | 78.1% |
| `motion_body_pos` | 0.01940 | 0.02 | 97.0% |
| `motion_body_ori` | 0.01655 | 0.02 | 82.8% |
| `motion_body_lin_vel` | 0.01864 | 0.02 | 93.2% |
| `motion_body_ang_vel` | 0.01821 | 0.02 | 91.0% |
| `action_rate_l2` | −0.00058 | 0 | — |
| `joint_limit` | −0.00010 | 0 | — |
| **合计** | **0.0876** | 0.1 | **87.6%** |

**读法**：身体位置/速度/角速度已接近满分；**根位置/根朝向是主要丢分项**（76–78%），因为策略没有全局状态估计，长 clip 会漂。失败率 3.8% 仍高于论文 0.019%，主要来自关节限位类动作（跪坐、倒立、箱上下来）。

### 3.3 12h vs 24h

| 指标 | 12h | 24h | 变化 |
|---|---|---|---|
| mean norm return（2k） | 0.8083 | 0.8742 | **+0.066** |
| 失败 | 111/2000（5.55%） | 76/2000（3.8%） | −1.75pp |
| world model nse8 | 0.0040 | 0.0048 | 略升（仍优于论文） |

**结论**：续训主要提升 actor 的经验量，世界模型没有变差到失控；剩余差距是「256 env vs 4096 env」的规模差，而不是算法 bug。

---

## 4. 失败分析（24h 权重）

76 条失败中最典型的三类：

| 类别 | 例子 | 失败步 | 根因 |
|---|---|---|---|
| 关节限位/跪坐 | `sit_on_heels_loop_002__A191_M` | 9 | 参考姿态超出 G1 关节限位；策略被限位惩罚拉回，根高对不上 |
| 倒立/翻转 | `handstand_ff_stop_270_R_003__A305`、`flip_180_R_004__A415` | 11 / 132 | 接触丰富、参考本身可能不可行；策略没有全局状态估计 |
| 箱上下来/攀爬 | `come_down_50cm_box_R_001__A243` | 12 | 论文数据过滤会去掉 box/chair/climb；本仓库 12GB 结果未过滤 |

**可操作的改进**：
1. 用 `filter_bones_seed.py` 去掉论文明确过滤的类别（stair/ladder/box/chair/sit/climb）；
2. 对关节限位类动作，在参考写入 sim 前做软限位裁剪（已有 `_write_reference_state_to_sim`），但仍可能因参考不可行而失败；
3. 加锚点观测（`--env.anchor-obs`）可显著改善根位置/朝向，但偏离论文口径；
4. 增加环境数/训练时长，优先补 actor 经验。

---

## 5. 世界模型误差

| 模型 | nse1 | nse8 | 论文 |
|---|---|---|---|
| 12h | 0.0032 | 0.0040 | 0.007–0.011 |
| 24h | — | 0.0048 | 0.007–0.011 |

**注意**：nse 是归一化状态误差（按 `err_scale`），不同实现/归一化不能直接比绝对值；本仓库的 0.004–0.005 与论文同量级或更好，但**不代表策略一定更好**。12GB 的瓶颈在 actor 经验，不在 WM。

---

## 6. 为什么不能直接说「复现了论文 0.90」

| 差异 | 论文 | 本仓库 12GB | 影响 |
|---|---|---|---|
| 观测 | 93×10，无状态估计 | 同 | 一致 |
| 目标 | 640（含锚点） | 680（无锚点） | 目标信息不同 |
| 数据 | 129,514 过滤后 | 142,220 未过滤 | 数据更难/更多 |
| 环境数 | 4096 | 256 | actor 经验少 16× |
| 训练 | 3h H100 | 24h 12GB | 总算力不同 |
| 失败率 | 0.019% | 3.8% | 差 ~200× |

**正确说法**：
> 在论文观测口径、未过滤 BONES-SEED、12GB 单卡/256 环境的降级设置下，本复现达到 0.8742（2000 条固定子集），世界模型误差优于论文；与论文 0.90 的剩余差距主要来自环境数/算力，而非算法实现。

---

## 7. 评测脚本的边界

- `run_benchmark` 用 `forced_frame` 让每个 env 从指定 clip 首帧开始；clip 队列按 `env_id + N` 推进；
- 一个 env 只跑一条 clip；2000 条 × 1024 env 分两批；
- `clip_end` 是 `time_out=True`，不计入失败；失败只统计 `term=True`；
- 评测不做 reset 噪声/域随机化/动作噪声；脚底摩擦固定 1.0；
- 如果 clip 短于 1 步或字段缺失，会在建库/加载时报错，不会静默跳过。

---

## 8. 复现这张表的步骤

1. 准备数据（[05](05-data-pipeline.md)），确认 `data/npz/bones_seed_g1` 条数；
2. 生成固定 2000 子集（seed=1）或使用论文同款 clip 列表；
3. 训练 12h（256 env）→ 评测 200 子集；
4. 续训 12h → 评测 2000 子集；
5. 保存 `benchmark_*.json`、`config.json`、git commit、GPU 信息；
6. 用本文 §3 的表格模板记录。

> 评测的随机性：`seed=0`、`sampling_mode="start"`、无噪声；同一 ckpt + 同一 clip 列表应复现同一结果（浮点/驱动差异除外）。
