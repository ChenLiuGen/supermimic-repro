# 12 · 开发日志与断点续跑

> **作用**：记录「做到了哪、证据在哪、下一步是什么、踩过什么坑」。它不是流水账，而是**可在会话中断/换人/换机器后恢复执行的检查点**。
> **原则**：每个里程碑 = 可验收产物 + 量化证据 + 一条可复制命令。

---

## 1. 状态台账

| 阶段 | 里程碑 | 状态 | 关键产物 | 证据 |
|---|---|---|---|---|
| 0 | 环境评估（GPU/磁盘/许可） | ✅ | 环境卡 | CUDA 可用；G1 模型可编译 |
| 1 | uv + mjlab + 冒烟 | ✅ | `.venv`、L0/L1 日志 | 32 env 训练 1 步通过 |
| 2 | LAFAN1 40 条转换 | ✅ | `data/npz/lafan1` | 40 条 / 2.45h |
| 2.5 | BONES-SEED 下载/解包 | ✅ | 142,220 CSV / 49GB | 分卷校验、CSV 计数 |
| 2.6 | CSV→50Hz npz | ✅ | 142,220 npz / 89GB / 287.6h | 0 失败、字段校验 |
| 2.7 | 紧凑库 | ✅ | 6.9GB fp16 / 51.5M 帧 | `build_library.py` 日志 |
| 3.1 | LAFAN1 2h 热身 | ✅ | `logs/lafan1_warmup/ckpt_latest.pt` | wm nse8 0.0085 |
| 3.2 | BONES 12h（12GB） | ✅ | `logs/bones_seed_12h/ckpt_latest.pt` | wm nse8 0.0040；200 子集 0.8170 |
| 3.3 | BONES resume 12h | ✅ | `logs/bones_seed_resume/ckpt_latest.pt` | 2000 子集 0.8742；失败 76/2000 |
| 3.4 | 组合动作 + viser | ✅ | `combined_demo.npz`、viser 8082 | 4 段 / 6134 帧 |
| 3.5 | 起身微调（HF） | ✅ | `policy_getup_260k.pt` | 起身 100%；2000 子集 0.912 |
| 4.1 | Appendix-F 评测 | ✅ | `benchmark_ckpt_latest.json` | 200/2000 子集 |
| 4.2 | CPU 无头渲染 | ✅ | `render_rollout.py`、`combined_actions.mp4` | 4 段 / 58s / 平均根误差 0.035–0.105m |
| 5.1 | policy-only 导出 | ✅ | 35.6MB ×2 | `export_policy.py` |
| 5.2 | 文档重组/脱敏 | ✅ | 本套 docs | 绝对路径/账号/硬件细节已清 |
| 5.3 | 开源脚手架 | ✅ | LICENSE/NOTICE/CI/模板 | lint + sanitize 可跑 |
| 5.4 | GitHub 发布 | ⬜ | remote/tag/release | 账号已替换为 `ChenLiuGen`；待 push/tag/release |

> 状态标记：✅ done / 🔄 doing / ⬜ todo / ⛔ blocked。每次完成一步更新本表 + commit。

---

## 2. 里程碑详情

### 2.1 环境（阶段 0–1）

- 训练栈：Python 3.12、torch 2.14.1+cu130、mujoco 3.16、mujoco-warp 3.16、warp 1.18、mjlab commit `8bb2bc9`。
- G1：29 关节、30 刚体；`nq/nv/nu = 36/35/29`；默认姿态为屈膝站姿。
- 关键坑：
  - 当前会话内 GPU 设备节点不可见，Docker `--gpus all` 可见；
  - 搬移过的 venv 需要 `LD_LIBRARY_PATH` 指向 `.venv/.../mujoco`；
  - 系统 `PYTHONPATH` 带 ROS 包会让 pytest 崩溃，命令前加 `env -u PYTHONPATH`。

### 2.2 数据（阶段 2）

- LAFAN1：40 条 / 2.451h（论文 2.45h）。
- BONES-SEED G1：`g1.tar.gz` 23.5GB → 解包 142,220 CSV / 49GB → 50Hz npz 89GB / 287.6h / 0 失败。
- 紧凑库：6.9GB fp16，142,220 条 / 51.5M 帧。
- 关键坑：
  - HF 大文件 302 签名重定向会让 `curl -C -` 断点失效；用签名 CDN + aria2 或 `hf download`；
  - 30→50Hz 的四元数 slerp 在相邻帧几乎相同时会退化；本仓库用向量化 slerp 与 scipy 对齐；
  - 关节顺序必须按 `joint_names`，不能按 CSV 列号猜。

### 2.3 训练（阶段 3）

| run | 环境 | 批 | 时长 | 迭代 | wm nse8 | 200/2000 子集 |
|---|---|---|---|---|---|---|
| `lafan1_warmup` | 256 | 256 | 2h | 20,450 | 0.0085 | — |
| `bones_seed_12h` | 256 | 256 | 12h | 119,800 | 0.0040 | 0.8170（200） |
| `bones_seed_resume` | 256 | 256 | +12h | 236,350 | 0.0048 | 0.8742（2000） |

- 12GB 单卡 ~2.8 it/s；训练回报 0.818；想象存活率 0.998。
- 关键坑：
  - 4096 env / 4096 batch 在 12GB 上必 OOM；256/256 是可行点；
  - `torch.compile` 首次编译 3–5 分钟，之后想象 fwd+bwd 约 4.5×；
  - MuJoCo Warp 的 solver 溢出 printf 是编译期常量，必须在 `put_model` 后、图捕获前关；否则慢 10×。

### 2.4 评测（阶段 4）

- 协议：Appendix F，整 clip、确定性、无噪声、无 DR、脚底摩擦 1.0。
- 2000 子集：`0.8742`，失败 76（3.8%），std 0.112，p5 0.668，p50 0.905。
- 分项：身体位置 97% 满分；根位置/朝向 76–78%；失败集中在跪坐/倒立/箱上下来。
- 关键坑：
  - `clip_end` 是超时，不计失败；
  - 评测必须用同一 ckpt + 同一 clip 列表；不要用训练回报代替 benchmark。

### 2.5 可视化（阶段 4）

- `play.py` 三路 viser：best clip 0.9714、worst clip 0.4094、组合动作。
- CPU 渲染：4 段 58s，960×540，25fps；每段根平均根误差 0.035–0.105m。
- 关键坑：
  - 零长度 ghost 胶囊（pelvis/waist、waist_roll/torso 重合）会让渲染器段错误 → 跳过；
  - 先创建 `Renderer` 再加载 torch/policy，否则某些 EGL 环境段错误；
  - 透明 ghost 需要 `transparent=True`，否则 alpha 不生效。

### 2.6 开源（阶段 5）

- policy-only 导出 35.6MB ×2；全量 224MB ckpt 走 HF。
- 文档从 14 篇根文档重组为 01–13 + appendix；统一版本/口径/术语。
- 脱敏：home 路径、用户名、邮箱、驱动/CPU/磁盘、HF token 名、内网 IP。
- 脚手架：CI（lint + sanitize）、issue/PR 模板、CITATION/NOTICE/SECURITY/CONTRIBUTING。

---

## 3. 关键决策与代价

| 决策 | 代价 | 是否回退 |
|---|---|---|
| 12GB 用 256 env | actor 经验少 16×，回报 0.874 vs 0.90 | 有更大卡时用 4096 |
| BONES 未过滤 | 数据更难（含 box/sit/handstand），失败率高 | 可加 manifest 重训 |
| 目标 680 维（非论文 640） | 不能严格同口径 | 可加 anchor 目标实现 |
| 组合动作按段重置 | 视频不是连续 2 分钟 | 可改用 yaw 对齐 + 混合连续版 |
| 不实现真机 | 只有 ONNX/设计 | 需 G1 硬件与安全验收 |

---

## 4. 断点续跑协议

```text
1. git log --oneline -10        # 最近提交
2. git status                   # 半成品
3. 读本文件 §1 状态台账          # 第一个未完成
4. 验证产物完整性               # 文件/权重/日志/数据
5. 从该步骤继续；完成 → 更新台账 + commit
```

**判定**：
- `✅`：产物在、命令可复现 → 跳过；
- `🔄`：先验证产物，再续；
- `⬜`：从这里开始；
- `⛔`：写清阻塞、已尝试、需要谁提供什么。

---

## 5. 每次实验的记录格式

```markdown
### <run-name> · <一句话>
- 日期：
- commit：
- 数据：<条数/小时/过滤>
- 观测：paper / anchor
- 环境/批/H：
- 硬件：<显存> / 单卡 or N 卡
- 时长/迭代：
- 指标：wm nse1/nse8、train_ret、imag_ret/surv
- 评测：协议/clip 数/回报/失败
- 异常/决定：
- 产物：<ckpt/benchmark/video>
```

---

## 6. 下一步（如果要继续）

| 优先级 | 任务 | 预期收益 |
|---|---|---|
| P0 | push `opensource` + `v0.1.0`，建 Release/Pages | 可发布 |
| P0 | 生成 GIF/海报，检查 README 链接 | 可传播 |
| P1 | 用 `filter_bones_seed.py` 重训 12GB 对照 | 失败率下降 |
| P1 | 实现 640 维 anchor 目标，做论文严格对照 | 口径一致 |
| P2 | 连续 2 分钟 yaw 对齐 + 混合视频 | 更好的 demo |
| P2 | ONNX parity + 真机控制器适配 | 上机前置 |
| P3 | 速度接口 / PPO 基线 / H×critic 消融 | 论文完整复现 |
