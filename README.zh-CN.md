# SuperMimic 复现 · 用可微世界模型做 G1 全身动作跟踪

[English](README.md) | **简体中文**

本仓库是对 **SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model**（[arXiv:2610.28480](https://arxiv.org/abs/2610.28480)，CoRL 2026）的独立从零复现：在 [mjlab](https://github.com/mujocolab/mjlab) / MuJoCo Warp 上实现「可微世界模型 + 短视野 BPTT actor-critic」，让 Unitree G1 跟踪大规模动作库中的参考动作。

![组合动作：走、慢跑、跳舞、跳跃](docs/assets/combined_actions.gif)

> 同一个策略连续完成四类动作。实心机器人 = 策略，蓝色半透明 = 参考动作。视频由 CPU MuJoCo 无 GPU 渲染，见 [docs/08-visualization.md](docs/08-visualization.md)。

---

## 这个仓库有什么

| 层 | 内容 |
|---|---|
| 算法 | 71 维状态可微世界模型、H=32 想象、BPTT 策略更新、GAE critic、按回报重置采样、解析奖励/终止/观测头 |
| 环境 | mjlab `ManagerBasedRlEnv`：多 clip 动作命令、10 帧本体历史、未来 10 帧目标、域随机化、`clip_end` 超时、可选起身训练 |
| 数据 | CSV/BVH → 50Hz `motion.npz`、BONES-SEED 过滤、紧凑 fp16 动作库（142k 条约 7GB）、组合动作拼接 |
| 训练 | 单卡 / `torchrun` 数据并行、`torch.compile` 想象、断点续训、Appendix-F 评测、推力/起身评测 |
| 可视化 | `play.py`（原生 MuJoCo 窗口 / viser 浏览器）+ **无需 GPU** 的 `render_rollout.py`（带参考 ghost 的 MP4） |
| 权重 | 两个 policy-only 检查点（各 35.6MB）：236k 跟踪基线、260k 起身版 |
| 文档 | 论文精读、环境、数据、训练、评测、可视化、部署、开源工作流、FAQ、完整复现计划/实验日志 |

---

## 结果速览

评测协议与论文 Appendix F 一致：每条 clip 从首帧确定性播放，无噪声、无域随机化；归一化回报 = Σ每步奖励 / (0.1 × 步数)，1.0 为完美跟踪；失败 = 骨盆高度/倾角终止在 clip 结束前触发。

| 实验 | 数据 | 硬件 | 观测 | 训练 | 归一化回报 | 失败 |
|---|---|---|---|---|---|---|
| 论文 Fig. 4a | LAFAN1 40 条 | 1×H100 | 论文 | 1.2 h | 0.82 | — |
| `e2` | LAFAN1 40 条 | 1×32GB | 论文 | 1.8 h | 0.56 | 9/40 |
| `e3` | LAFAN1 40 条 | 1×32GB | +锚点相对 | 1.66 h | 0.824 | 5/40 |
| `e3` 长跑 | LAFAN1 40 条 | 1×32GB | +锚点相对 | 3.3 h | **0.904** | 3/40 |
| `e5` | BONES-SEED 129.9k | 1×32GB | +锚点相对 | 4.2 h | **0.934**（2k 子集） | 6/2,000 |
| **本仓库 12h** | BONES-SEED 142.2k | **1×12GB** | 论文 | 12 h | 0.808（2k 子集） | 111/2,000 |
| **本仓库 24h** | BONES-SEED 142.2k | **1×12GB** | 论文 | 12h + 12h 续训 | **0.874**（2k 子集） | 76/2,000 |
| 论文 Table A.8 | BONES-SEED 129.5k | 1×H100 | 论文 | 3 h | >0.90 | 25/129,514 |

**本仓库的主结果**：12GB 单卡、256 环境（论文 4096）、12h + 12h 续训，在固定 2000 条 BONES 子集上达到 **0.874**；世界模型 8 步误差 **0.0040–0.0048**（优于论文 0.007–0.011）。与论文的剩余差距主要在 actor 经验量，不在世界模型精度。完整口径与 caveat 见 [docs/07-evaluation.md](docs/07-evaluation.md)。

> ⚠️ 比较数字前先读 caveat：32GB 的 `e3/e5` 用了 BeyondMimic 式锚点相对观测，**不是**论文观测口径；`e2` 才是论文口径，在 LAFAN1 上封顶 0.56。本仓库 12GB 结果用论文口径，但 BONES 数据未做论文的 129,514 条过滤（用了 142,220 条）。这些偏离都写在文档里。

---

## 快速开始

```bash
git clone https://github.com/YOUR_GITHUB_USER/supermimic-repro.git
cd supermimic-repro
uv sync
uv sync --group render   # 可选：无 GPU 渲染 MP4/GIF

# 交互回放（有显示器 → 原生窗口；无显示器 → viser 浏览器）
uv run python scripts/play.py --ckpt weights/policy_getup_260k.pt \
  --npz-dir data/npz/lafan1 --clips walk1_subject1 --viewer viser

# 无 GPU 生成组合动作视频
MUJOCO_GL=egl uv run --group render python scripts/render_rollout.py \
  --ckpt weights/policy_getup_260k.pt \
  --npz data/npz/bones_seed_g1/combined_demo.npz \
  --segments docs/assets/combined_demo_segments.json \
  --out videos/combined_actions.mp4
```

训练：

```bash
# LAFAN1 冒烟
uv run sm-train --run-name smoke --data.npz-dir data/npz/lafan1 \
  --env.num-envs 256 --policy-trainer.batch-size 256 --schedule.max-hours 1

# BONES-SEED 12GB 配置
uv run sm-train --run-name bones_seed_12h \
  --data.library data/library/bones_seed_compact.pt \
  --env.num-envs 256 --policy-trainer.batch-size 256 --schedule.max-hours 12
```

数据不随仓库分发；LAFAN1 / BONES-SEED 的下载与转换见 [docs/05-data-pipeline.md](docs/05-data-pipeline.md)。

---

## 文档导航

| 文档 | 回答什么 |
|---|---|
| [docs/01-overview.md](docs/01-overview.md) | 复现了什么、与论文/官方代码的差异、如何阅读本仓库 |
| [docs/02-paper-notes.md](docs/02-paper-notes.md) | 论文精读：动机 → 架构 → 损失 → 数据 → 信息流 → 侧滚例子 |
| [docs/03-workflow.md](docs/03-workflow.md) | 具身智能仿真开发工作流：阶段/门禁、L0–L5 测试、智能体闭环、断点续跑 |
| [docs/04-environment.md](docs/04-environment.md) | uv/CUDA/MuJoCo Warp/无头 EGL 环境构建与排错 |
| [docs/05-data-pipeline.md](docs/05-data-pipeline.md) | 数据下载、clip vs motion、重定向、50Hz 转换、紧凑库、组合动作 |
| [docs/06-training.md](docs/06-training.md) | 训练算法、配置、12GB 调参、续训、起身、多卡 |
| [docs/07-evaluation.md](docs/07-evaluation.md) | Appendix-F 协议、复现表、分项指标、失败分析 |
| [docs/08-visualization.md](docs/08-visualization.md) | play.py、viser、CPU 无头渲染、视频/GIF 制作 |
| [docs/09-deployment.md](docs/09-deployment.md) | ONNX 导出、VLA 接入、真机路径、安全与局限 |
| [docs/10-open-source-playbook.md](docs/10-open-source-playbook.md) | GitHub 开源发布流程、模板、仓库设置、内容调谐 |
| [docs/11-video-and-bilibili.md](docs/11-video-and-bilibili.md) | 视频规格与 B 站上传步骤 |
| [docs/12-development-log.md](docs/12-development-log.md) | 脱敏后的里程碑、决策与踩坑记录 |
| [docs/13-faq.md](docs/13-faq.md) | 常见报错与修复 |
| [docs/appendix/](docs/appendix/) | 论文数值转录（U1–U20）、完整复现计划、实验日志、评审日志 |

---

## 范围与局限

- **只做仿真**。真机部署是设计与 ONNX 导出路径，不是已上机验证的结果，见 [docs/09-deployment.md](docs/09-deployment.md)。
- **单卡结果**。代码支持 `torchrun` 数据并行，但 12GB 主结果是单卡；未实现 PPO-Sim / PPO-WM 基线、速度接口、H×critic 消融。
- **硬拼接**。`make_combined_demo.py` 支持可选的 yaw 对齐与混合；默认 demo 只做 xy 对齐，视频按段重置，连续 2 分钟在 walk→jog 边界会漂移。这是当前参考动作构建器的真实局限。
- **数据许可**。BONES-SEED 不随仓库分发；权重在其上训练，商用前请核对数据条款。代码为 MIT。
- **版本固定**。mjlab 固定 commit `8bb2bc9`、MuJoCo/MuJoCo Warp 3.16；官方仓库后续已迁到 MuJoCo 4.x，两套栈不要混用。

---

## 引用与许可

论文引用与仓库引用见 [README.md](README.md#citation)。代码使用 [MIT License](LICENSE)；权重为 BONES-SEED 衍生物，仅供研究使用，详见 [weights/README.md](weights/README.md) 与 [NOTICE](NOTICE)。

G1 MJCF 与执行器参数来自 [mjlab](https://github.com/mujocolab/mjlab)（Apache-2.0）；MuJoCo / MuJoCo Warp 为 Apache-2.0。论文、图表与 BONES-SEED 版权归各自作者所有。
