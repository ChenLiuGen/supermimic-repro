# 01 · 项目总览：复现了什么，为什么这样组织

> **一句话**：把 SuperMimic 的「可微世界模型 + 想象 BPTT」从论文变成一套可运行、可评测、可复现、可在 12GB 单卡上跑通的工程；同时把开发过程中的方法论文档化，供后续具身智能仿真项目复用。

---

## 1. 项目定位

### 1.1 这不是官方代码的镜像

官方实现（[HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic)）是论文作者的代码；本仓库是**独立复现**：

- 复用 mjlab 的 G1 资产、仿真封装、Manager API、跟踪奖励/终止函数；
- **重写**：多 clip 动作库、未来 K 帧目标、按回报的重置采样、完整状态读写、可微 FK、世界模型、想象/BPTT 训练器、Appendix-F 评测、无 GPU 渲染器、起身训练扩展；
- 不使用 rsl_rl，不使用官方 `supermimic` 的训练器。

这样做的价值：
1. 能逐行解释每个张量从哪来、到哪去，而不是「跑通但讲不清」；
2. 能在小显存上做降级实验（256 环境 vs 论文 4096），得到可复现的低成本基线；
3. 把「论文 → 代码 → 评测 → 可视化 → 开源」的链路完整走一遍，形成可复用的工作流。

### 1.2 做了什么 / 没做什么

| 做了 | 没做（或只给方案） |
|---|---|
| Algorithm A.1 全流程：采数据 → 拟合世界模型 → 想象 H=32 → BPTT 更新策略 → GAE critic | PPO-Sim / PPO-WM 基线 |
| Table A.1–A.6 的观测、奖励、终止、网络、超参、Appendix-F 评测 | 速度接口与蒸馏（Appendix B） |
| LAFAN1 40 条 + BONES-SEED 142,220 条数据管线、紧凑 fp16 库（约 7GB） | H×critic 消融、多接口联训 |
| 单卡 + `torchrun` 数据并行、断点续训、get-up 微调 | 真机部署与安全认证 |
| GPU 无头渲染、组合动作视频、GIF | 地形/物体交互（论文同样未做） |
| 完整文档：精读、环境、数据、训练、评测、部署、开源流程 | 官方权重复现（官方未公开权重） |

> 真机部分只做到「ONNX 导出 + 控制接口设计 + 安全清单」，不声称已上机。论文的真机结果不可由本仓库单独复现。

---

## 2. 系统全景

```mermaid
flowchart LR
  A["动作数据<br/>LAFAN1 / BONES-SEED"] --> B["50 Hz motion.npz<br/>关节角 + 刚体位姿 + 速度"]
  B --> C["紧凑动作库<br/>fp16 .pt（约 7GB）"]
  C --> D["mjlab 环境<br/>多 clip 命令 + 奖励/终止"]
  D --> E["回放池<br/>1000 步/env"]
  E --> F["世界模型<br/>71 维状态动力学 MLP"]
  F --> G["想象 H=32<br/>解析奖励/终止/观测"]
  G --> H["BPTT 更新策略<br/>GAE 更新 critic"]
  H --> I["policy.pt<br/>35.6MB"]
  I --> J["play.py<br/>viser / 原生窗口"]
  I --> K["render_rollout.py<br/>CPU MuJoCo → MP4"]
  I --> L["ONNX<br/>真机/边缘"]
```

**一个控制步**：策略输出 29 维归一化动作 → `q_sp = q0 + α ⊙ a` → 位置执行器 PD → MuJoCo Warp 4×5ms 子步 → 50Hz 观测。

**一个训练步**：仿真采 1 步 × N env → 存回放池 → 世界模型拟合 k=8 窗口 → 从回放池起点想象 H=32 → BPTT 策略梯度 + GAE critic。

---

## 3. 与论文的关键差异（先看这张表）

| 项 | 论文 | 本仓库 | 影响 |
|---|---|---|---|
| 观测 | 93 维本体 × 10 帧，无状态估计 | 同论文（`anchor_obs=False`） | 12GB 主结果用此口径 |
| 目标 | 未来 10 帧 × 64 = 640 维，含锚点相对朝向 | 680 维：未来 10 帧 × 68（关节角/速 + 重力 + 角速度 + 线速度 + 根高） | **不是论文的 640 维目标**；这是复现中的明确偏离，e3/e5 另加 9 维锚点观测接近 BeyondMimic |
| 世界模型状态 | rep_state 68 + aux 7 = 71（GenCoord） | 同 | — |
| 世界模型损失 | 式 1 含状态/奖励/观测/终止四项 | 只学状态 MSE（奖励/终止解析算） | 与官方发布代码一致 |
| 训练长度 | 320,000 迭代 | 默认 320k，可 `--schedule.total-iterations` 覆盖 | — |
| 数据 | BONES-SEED 129,514 / 264.56h | 142,220 / 287.6h（未做论文名字/可行性过滤） | 12GB 结果数据更多但更难 |
| 环境数 | 4096 / 卡 | 12GB 用 256；32GB 用 4096 | 12GB 的 actor 经验少 16× |
| 多卡 | 论文附录 D data parallel + √2 lr | 本仓库实现 torchrun + 显式 all-reduce | 已验证 4 卡 91% 效率 |

> 这些差异不是「实现错误」，而是算力/目标维度上的明确取舍。所有实验表都标注口径，避免把 0.934（锚点观测）和 0.874（论文观测）直接混为一谈。

---

## 4. 仓库结构

```text
.
├── README.md / README.zh-CN.md
├── LICENSE / NOTICE / CITATION.cff
├── pyproject.toml / uv.lock
├── src/supermimic/
│   ├── config.py              # 全部超参的 dataclass 树（tyro CLI）
│   ├── data/                  # CSV→npz、replay buffer、recorder
│   ├── envs/                  # mjlab 环境、命令、观测、奖励、终止、state_io
│   ├── kinematics/            # 可微 G1 FK（位置 + 速度）
│   ├── world_model/           # 动力学 MLP、终止/奖励/观测头、WM trainer
│   ├── imagination/           # 想象 rollout、Eq.2 目标、GAE、BPTT
│   ├── policy/                # MotionEncoder + Decoder + Critic
│   ├── training/              # 主循环、cosine LR、数据并行
│   └── eval/                  # Appendix-F benchmark
├── scripts/
│   ├── data/                  # csv_to_npz_batch / filter_bones_seed / build_library
│   ├── train.py               # sm-train 入口
│   ├── play.py                # 交互回放
│   ├── eval_benchmark.py      # 整 clip 评测
│   ├── render_rollout.py      # CPU 无头渲染（本仓库新增）
│   ├── export_policy.py       # 全量 ckpt → policy-only（本仓库新增）
│   └── make_combined_demo.py  # 组合动作拼接（可选 yaw 对齐/混合）
├── tests/                     # FK/解析头/环境/世界模型/想象/数据 的数值对拍
├── docs/                      # 本套文档
├── weights/                   # 两个 policy-only 检查点
└── videos/                    # 渲染产物
```

---

## 5. 关键设计决策（D1–D22 摘要）

完整决策记录见 [appendix/reproduction-plan.md](appendix/reproduction-plan.md) 第 4 节。这里只列影响最大的几条：

| 决策 | 选择 | 理由 |
|---|---|---|
| D1 底座 | mjlab commit `8bb2bc9` | 论文共同作者的框架；锁 commit 保证可复现 |
| D2 训练器 | 自写 BPTT + GAE | 官方训练器不在 supermimic 仓库；rsl_rl 不适用 |
| D3 动作空间 | 29 维归一化关节目标 | 与 G1 执行器/论文一致 |
| D4 观测 | 93 维 × 10 帧（论文口径） | 先对齐论文，再讨论锚点观测 |
| D5 目标 | 680 维未来 10 帧特征 | 论文 640 维含锚点朝向；本实现选择纯参考特征 + 可选 9 维锚点 |
| D8 域随机化 | 摩擦、encoder bias、躯干质心；不加随机推 | 世界模型是确定性的，学不了状态跳变 |
| D9 动作噪声 | 执行时加 N(0, 0.1²)，观测用干净动作 | 世界模型拟合「实际执行」的动作 |
| D12 训练长度 | 320k 迭代 / UTD 0.4 | 对齐论文 Table A.5 |
| D14 重置采样 | 1 秒 bin + 回报 EMA + 均匀/难例/记忆混合 | 难动作多练，但不过拟合 |
| D22 起身 | 免疫终止 + 推力 + 躺姿重置 | 论文没有摔倒后恢复能力；这是本仓库的扩展 |
| 渲染 | CPU MuJoCo + EGL/OSMesa | 无 GPU 也能产出可复现视频 |

---

## 6. 如何阅读这套文档

| 你的目标 | 建议路径 |
|---|---|
| 快速跑起来 | README Quickstart → [04-environment](04-environment.md) → [08-visualization](08-visualization.md) |
| 看懂论文 | [02-paper-notes](02-paper-notes.md)（六站式精读）→ [appendix/paper-spec](appendix/paper-spec.md)（逐条数值） |
| 复现训练 | [05-data-pipeline](05-data-pipeline.md) → [06-training](06-training.md) → [07-evaluation](07-evaluation.md) |
| 做具身仿真项目 | [03-workflow](03-workflow.md)（阶段/门禁/测试/智能体闭环） |
| 接真机/VLA | [09-deployment](09-deployment.md) |
| 把这个仓库开源 | [10-open-source-playbook](10-open-source-playbook.md) → [11-video-and-bilibili](11-video-and-bilibili.md) |

---

## 7. 事实来源与可信度

本文档的数值分三类，阅读时请注意：

1. **论文数值**：来自 arXiv 2610.28480v2 与附录；在 `appendix/paper-spec.md` 有逐条转录和「未指明」清单 U1–U20。
2. **本仓库实测**：来自 `logs/<run>/config.json`、`benchmark_*.json`、`docs/appendix/experiments.md`；12GB 主结果可追溯到 `bones_seed_12h` / `bones_seed_resume`。
3. **上游复现参考**：32GB 的 e2/e3/e5 结果来自同一套代码在 32GB 卡上的运行记录；与 12GB 结果分表列出，不混用。

如果发现文档与代码冲突，**以代码和 `config.json` 为准**；欢迎提 issue 修正文档。
