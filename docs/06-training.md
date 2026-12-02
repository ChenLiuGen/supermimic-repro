# 06 · 训练：世界模型 + 想象 BPTT

> **一句话**：训练循环交替做三件事——在仿真器里采数据、用回放池拟合世界模型、在模型里想象 32 步并用 BPTT 更新策略；价值网络补 32 步之后的回报。
> 本文给命令、配置、显存调参、续训、起身微调和多卡；原理见 [02-paper-notes](02-paper-notes.md)。

---

## 1. 训练循环（Algorithm A.1）

```mermaid
flowchart LR
  A["仿真器<br/>N env, 1 step"] --> B["回放池<br/>1000 步/env"]
  B --> C["拟合世界模型<br/>k=8 自回归, 10×2048"]
  C --> D["冻结 WM<br/>想象 H=32"]
  B --> D
  D --> E["BPTT 策略<br/>Σ γ^t ĉ_t r̂"]
  D --> F["GAE critic<br/>5 epoch × 4 minibatch"]
  E --> A
  F --> A
```

**一次迭代**：
1. 策略对当前 obs 出动作，环境走 1 个控制步（50Hz，4×5ms 子步），transition 进回放池；
2. 达到 UTD 0.4 后：世界模型更新 1 次（10 批 × 2048 窗口，k=8）；
3. 策略更新 1 次（想象 H=32，BPTT），critic 在同一批 detach rollout 上拟合 GAE；
4. 每 50 迭代打日志，每 4000 迭代存 checkpoint，到 `max_hours` 停。

**网络规模**（本仓库实测）：

| 模块 | 参数量 |
|---|---|
| 世界模型（Dynamics 3×2048 + 终止头 + 解析头） | 8.82M |
| 策略（Encoder 3×2048 + Decoder 3×2048） | 8.89M |
| Critic（256×128） | 0.235M |

---

## 2. 配置速查

所有配置在 `src/supermimic/config.py`，用 tyro 暴露为 CLI。最常用的：

| CLI | 默认 | 说明 |
|---|---|---|
| `--run-name` | `debug` | 日志目录 `logs/<run>` |
| `--data.npz-dir` | `data/npz/lafan1` | npz 目录 |
| `--data.library` | None | 紧凑库 `.pt`；设置后自动 `compact_library=True` |
| `--data.clips` | None | 只训练指定 clip 名 |
| `--data.limit` | None | 只取前 N 条（冒烟用） |
| `--data.manifest` | None | `filter_bones_seed.py` 的 csv |
| `--env.num-envs` | 4096 | 并行环境数；12GB 用 256 |
| `--env.future-frames` | 10 | 目标未来帧数；goal_dim = 10×68 |
| `--env.anchor-obs` | False | 加 9 维锚点相对观测（偏离论文） |
| `--env.episode-length-s` | 10 | 回合上限；评测时设 1e5 让 clip_end 决定 |
| `--env.action-noise-std` | 0.1 | 执行动作噪声 |
| `--env.obs-noise` / `--env.reset-noise` / `--env.domain-randomization` | True | 评测时全关 |
| `--env.sampling-mode` | `return` | `return` / `uniform` / `start` |
| `--env.immune-probability` | 0.0 | 关闭根终止的回合比例（get-up） |
| `--env.lie-probability` | 0.0 | 躺姿重置比例（get-up） |
| `--env.push-interval-s` | None | 推力间隔（get-up） |
| `--env.push-speed` | 4.0 6.0 | 水平推力范围 |
| `--schedule.max-hours` | None | 墙钟上限 |
| `--schedule.total-iterations` | 320000 | 总迭代 |
| `--policy-trainer.batch-size` | 4096 | 想象批；12GB 用 256 |
| `--wm-trainer.batch-size` | 2048 | WM 批 |
| `--wm-trainer.compile` | `default` | `torch.compile` 模式 |
| `--resume` | None | 从全量 ckpt 续训 |
| `--device` | `cuda:0` | 单卡设备 |

> `--env.num-envs` 和 `--policy-trainer.batch-size` 是显存第一、第二大户；12GB 同时降到 256。

---

## 3. 从 LAFAN1 开始（推荐）

### 3.1 冒烟（32 env，几分钟）

```bash
env -u PYTHONPATH uv run sm-train --run-name smoke \
  --data.npz-dir data/npz/lafan1 \
  --env.num-envs 32 --policy-trainer.batch-size 32 \
  --schedule.max-hours 0.1
```

看日志：
- `it 50 | ... wm nse1 ... nse8 ... imag_ret ... surv ...`
- `logs/smoke/config.json`
- `logs/smoke/tb/`（TensorBoard）

### 3.2 正式小跑（256 env，2h，12GB）

```bash
env -u PYTHONPATH uv run sm-train --run-name lafan1_2h \
  --data.npz-dir data/npz/lafan1 \
  --env.num-envs 256 --policy-trainer.batch-size 256 \
  --schedule.max-hours 2
```

产物：`logs/lafan1_2h/ckpt_latest.pt`、`ckpt_0004000.pt`…、`config.json`、`tb/`。

### 3.3 评测

```bash
env -u PYTHONPATH uv run python scripts/eval_benchmark.py \
  --ckpt logs/lafan1_2h/ckpt_latest.pt \
  --npz-dir data/npz/lafan1 \
  --num-envs 40
```

---

## 4. BONES-SEED 全量（12GB 主结果）

### 4.1 建库

见 [05-data-pipeline](05-data-pipeline.md) §3.5。产物约 6.9GB。

### 4.2 12h 训练

```bash
env -u PYTHONPATH uv run sm-train --run-name bones_seed_12h \
  --data.library data/library/bones_seed_compact.pt \
  --env.num-envs 256 --policy-trainer.batch-size 256 \
  --schedule.max-hours 12
```

**实测**（12GB 单卡）：
- ~2.8 it/s；12h 到 119,800 迭代；
- `train_ret 0.818`；`wm nse1 0.0032 / nse8 0.0040`；`imag_ret 2.681`；`surv 0.998`；
- Appendix-F 200 子集：`mean_norm_return 0.8170`，失败 7/200。

### 4.3 续训 12h（24h 主结果）

```bash
env -u PYTHONPATH uv run sm-train --run-name bones_seed_resume \
  --resume logs/bones_seed_12h/ckpt_latest.pt \
  --data.library data/library/bones_seed_compact.pt \
  --env.num-envs 256 --policy-trainer.batch-size 256 \
  --schedule.max-hours 12
```

**实测**：
- 从 119,800 迭代继续到 236,350；
- 2000 子集：`mean_norm_return 0.8742`（95% CI [0.869, 0.879]），失败 76/2000 = 3.8%；
- 世界模型 nse8 0.0048。

> 续训时回放池不保存，前 40 步重新填充；`bin_return/bin_memory` 会从 ckpt 恢复，所以重置采样器的「难例记忆」不会丢。

---

## 5. 显存调参（12GB 实战）

按影响从大到小：

| 参数 | 论文 | 12GB | 说明 |
|---|---|---|---|
| `--env.num-envs` | 4096 | **256** | 仿真并行数；显存/吞吐主开关 |
| `--policy-trainer.batch-size` | 4096 | **256** | 想象批；BPTT 显存大户 |
| `--wm-trainer.batch-size` | 2048 | **2048**（可 1024） | WM 窗口批 |
| `--wm-trainer.batches-per-update` | 10 | 10（可 6） | WM 更新批数 |
| `--policy-trainer.horizon` | 32 | 32（必要时 16） | 想象长度 |
| `--env.replay-capacity` | 1000 | 1000 | 每 env 步数 |

**OOM 应急顺序**：`num-envs 256→128→64` → `policy batch 256→128` → `wm batch 2048→1024` → `horizon 32→16`。
**速度优先**：`--wm-trainer.compile default`（首次编译约 3–5 分钟，之后想象 fwd+bwd 约 4.5× 加速）。

**12GB 的物理上限**：256 env × 256 batch 的有效经验量只有论文 4096×4096 的 1/256；世界模型可以更准，但 actor 需要更多环境交互。这是 0.874 vs 0.90 的主因。

---

## 6. 多卡（torchrun）

本仓库实现了**显式梯度 all-reduce**（不是 DDP）：每个 rank 有自己的仿真器和回放池，反传后 all-reduce 梯度，学习率 ×√world。

```bash
env -u PYTHONPATH uv run torchrun --nproc_per_node 4 -m supermimic.scripts.train \
  --run-name bones_4gpu \
  --data.library data/library/bones_seed_compact.pt \
  --env.num-envs 4096 --policy-trainer.batch-size 2048 \
  --schedule.max-hours 20
```

- 一进程一卡；`scripts/train.py` 按 `LOCAL_RANK` 设 `CUDA_VISIBLE_DEVICES`（MuJoCo Warp 总用第一张可见卡）。
- 跳过坏卡：`CUDA_VISIBLE_DEVICES=0,2,3 ... --nproc_per_node 3`。
- 实测 4 卡效率 91%（每卡 4096 env / 4096 batch）。
- 多卡结果与单卡不是严格同口径（有效批量更大），引用时注明。

---

## 7. 起身（get-up）微调

论文只有骨盆高度/倾角两条失败终止，策略没见过摔倒后的状态。get-up 训练让一部分回合关闭失败终止、加击倒推力、并从躺姿开始重置：

```bash
env -u PYTHONPATH uv run sm-train --run-name getup \
  --resume logs/<tracking_run>/ckpt_latest.pt \
  --data.library data/library/<library>.pt \
  --env.num-envs 4096 \
  --env.immune-probability 0.3 \
  --env.push-interval-s 2.0 4.0 --env.push-speed 4.0 6.0 \
  --env.lie-probability 0.1
```

三个开关：
- `--env.immune-probability`：目标比例的**存活回合**关闭根终止；免疫回合不更新重置采样器，世界模型不预测其终止，critic 额外输入 immune 标志（策略不看）。
- `--env.push-interval-s` / `--env.push-speed`：每 2–4s 一次根部速度冲量（水平 4–6m/s，30% 附带向下）；被推的那一步不进 WM 训练窗口。
- `--env.lie-probability`：从俯卧/仰卧/侧卧落地开始的重置比例；这类回合一律免疫。

**结果**（HF `supermimic_getup`，260k 迭代）：俯卧/仰卧/侧卧起身成功率 100%（中位 1.3–1.5s），4–6m/s 推力推倒率 0%，2000 条 BONES 平地子集跟踪回报 0.912。

> get-up 权重已包含在 `weights/policy_getup_260k.pt`；完整训练状态见 [weights/README.md](../weights/README.md)。

---

## 8. 监控与判断「训练是否正常」

| 指标 | 正常趋势 | 异常信号 |
|---|---|---|
| `wm/nse_1step` | 0.002–0.01 | 长时间 >0.02 或不降 |
| `wm/online_nse_8step` | 0.004–0.012 | 发散、随迭代上升 |
| `policy/imag_return_undisc` | 上升 | 卡住/下降 |
| `policy/imag_survival_H` | 0.9–1.0 | 早期低正常，长期 <0.5 说明想象在摔 |
| `train/episode_norm_return` | 上升 | 长期 <0.1 或 NaN |
| `sampler/bin_return_mean` | 缓慢上升 | 剧烈震荡 |
| `time/sim/wm/policy` | 稳定 | policy 占比 >80% → 检查 compile/显存交换 |

**三个常见误判**：
1. 训练回报涨但评测不涨 → 训练用了 return-based 复位（难例多），评测是整条 clip；正常，需看 benchmark。
2. 世界模型更准但策略更差 → 模型误差不是瓶颈，actor 经验/探索不够。
3. `imag_ret` 很高但真实回报低 → 世界模型有 model exploitation；看 8 步误差和长跑。

---

## 9. 复现实验的最小清单

- [ ] 固定 seed（`--seed 0`）
- [ ] 记录 `config.json`
- [ ] 记录数据版本/条目数/小时数
- [ ] 记录 GPU 型号/显存/环境数/批大小
- [ ] 记录训练墙钟与迭代数
- [ ] 评测用同一 ckpt、同一协议、同一 clip 列表
- [ ] 报告失败定义和失败数，不只报平均回报
- [ ] 与 zero/random/旧 ckpt 对照

---

## 10. 下一步

训练出 ckpt 后，进入 [07-evaluation](07-evaluation.md) 做 Appendix-F 评测，或 [08-visualization](08-visualization.md) 回放/渲染。
