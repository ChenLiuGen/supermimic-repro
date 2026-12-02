# 03 · 具身智能仿真开发工作流：从一张白纸到可验证的机器人策略

> 本文是「本工程怎么做出来的」的方法论沉淀，也是可复用的项目模板。
> 目标不是列一堆命令，而是回答三个问题：
> 1. 一个具身仿真项目应该分几个阶段、每阶段交付什么？
> 2. 每个阶段的「通过/不通过」如何**自动判定**，而不是靠感觉？
> 3. 会话中断、网络失败、实验爆炸后，如何**不从头再来**？

---

## 1. 五条原则

| 原则 | 落地方式 |
|---|---|
| **以代码/日志为地面真相** | 文档里的版本、维度、数字必须能追溯到 `config.json`、测试或论文原文；发现冲突先改文档 |
| **每个阶段有门禁** | 门禁 = 可执行命令 + 量化阈值 + 产物清单；未通过不进入下一阶段 |
| **小步提交 + 可恢复** | 每完成一个可验收步骤 → 更新状态台账 + git commit；中断后按台账续跑 |
| **先穿刺再放大** | 先用 1 条 clip / 32 env / 1 步训练穿刺全链路，再上全量数据/多卡 |
| **基线与消融同行** | 任何「策略变好了」都要有 zero/random/旧权重对照；任何「世界模型准了」都要有 1/8 步误差 |

---

## 2. 全景流程

```mermaid
flowchart TD
  P0["阶段 0 · 环境评估<br/>GPU/驱动/磁盘/许可"] --> G0{"门禁 0<br/>GPU 可用？"}
  G0 -- 否 --> P0F["修驱动 / Docker / 云 GPU"]
  P0F --> G0
  G0 -- 是 --> P1["阶段 1 · 环境构建<br/>uv + mjlab + 冒烟"]
  P1 --> G1{"门禁 1<br/>L0/L1 通过？"}
  G1 -- 否 --> P1
  G1 -- 是 --> P2["阶段 2 · 数据管线<br/>下载 → 转换 → 紧凑库"]
  P2 --> G2{"门禁 2<br/>样本/全量校验？"}
  G2 -- 否 --> P2
  G2 -- 是 --> P3["阶段 3 · 训练<br/>小数据 → 全量 → 续训"]
  P3 --> G3{"门禁 3<br/>L2/L3 通过？"}
  G3 -- 否 --> P3
  G3 -- 是 --> P4["阶段 4 · 评测与可视化<br/>Appendix-F + 视频"]
  P4 --> G4{"门禁 4<br/>L4/L5 通过？"}
  G4 -- 否 --> P4
  G4 -- 是 --> P5["阶段 5 · 交付<br/>权重/文档/开源/真机方案"]
```

### 阶段与产物

| 阶段 | 输入 | 关键动作 | 产物 | 门禁 |
|---|---|---|---|---|
| 0 环境评估 | 一台机器 | 查 GPU/驱动/磁盘/网络/许可；跑最小 CUDA 容器 | 环境卡（硬件、版本、限制） | GPU `torch.cuda.is_available()` 为真；否则换机器/容器 |
| 1 环境构建 | 环境卡 | `uv sync`、导入自检、G1 环境 reset/step | `.venv`、`uv.lock`、L0/L1 日志 | 依赖版本与锁一致；32 env 训练 1 步不 OOM/NaN |
| 2 数据管线 | 动作数据 | 下载、解包、50Hz 转换、过滤、建紧凑库 | `data/npz/…`、`library.pt`、数据卡 | 条数/时长/字段/速度检查；1 条 clip 可被环境加载 |
| 3 训练 | 数据 + 代码 | LAFAN1 热身 → 全量 → resume/get-up | `ckpt_*.pt`、TensorBoard、run card | 世界模型 8 步误差达标；训练回报不崩；显存/吞吐可接受 |
| 4 评测/可视化 | 权重 | Appendix-F、推力、get-up、play/render | `benchmark_*.json`、MP4/GIF | 回报/失败率达到目标或解释清楚；视频与指标同权重 |
| 5 交付 | 全部 | 权重导出、文档、开源、真机方案 | README、docs、weights、release | 复现命令可从他机执行；许可证/脱敏/CI 通过 |

> **门禁 0 是人机断点**：驱动、Docker 权限、云账号通常需要人确认。Agent 可以做检测和给方案，但不能假设有权限。

---

## 3. 门禁与测试：L0–L5

### L0 · 环境自检

```bash
uv run python - <<'PY'
import sys, torch, mujoco, warp, mjlab
print("python", sys.version)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("mujoco", mujoco.__version__)
print("warp", warp.__version__)
print("mjlab", getattr(mjlab, "__version__", "ok"))
assert torch.cuda.is_available(), "no CUDA: training needs a GPU"
PY
```

**通过**：CUDA 可用；`mujoco`/`warp`/`mjlab` 可导入；版本与 `uv.lock` 一致。
**失败**：无 GPU → 换机器；`libmujoco.so` 找不到 → 设 `LD_LIBRARY_PATH`（见 [04](04-environment.md)）。

### L1 · 冒烟训练

```bash
uv run sm-train --run-name smoke --data.npz-dir data/npz/lafan1 \
  --env.num-envs 32 --policy-trainer.batch-size 32 --schedule.max-hours 0.1
```

**通过**：启动、reset、rollout、世界模型更新、策略更新各至少 1 次；无 OOM/NaN；能存 checkpoint。
**失败**：OOM → 降 env/batch；`clip_end` 立即触发 → 检查参考动作 fps/字段；loss NaN → 降 lr/查数据。

### L2 · 数值对拍（CPU 可跑）

```bash
env -u PYTHONPATH uv run pytest -q \
  tests/test_g1_fk.py tests/test_analytic_heads.py tests/test_motion_convert.py
```

**通过**：
- 可微 FK 与 MuJoCo 的误差：fp64 < 1e-9，fp32 < 2e-5；
- 解析奖励/观测与 mjlab 逐项一致（< 2e-5）；
- CSV→npz 的 fps/四元数/速度与参考实现一致（slerp 与 scipy 一致到 1e-9）。

> 这些测试是「世界模型训练信号是否可信」的地基。地基不对，后面所有指标都不可信。

### L3 · 世界模型精度

在验证窗口上滚 8 步，算归一化状态误差：

```text
nse8 = mean(||ŝ_8 − s_8|| / scale) < 0.015
```

本仓库实测 0.0040–0.0048；论文 0.007–0.011。**通过**：<0.015 且不随训练发散。
**失败**：检查状态归一化、显式积分、终止头、数据窗口是否跨 clip。

### L4 · 跟踪质量（Appendix-F）

```bash
uv run python scripts/eval_benchmark.py \
  --ckpt logs/bones_seed_resume/ckpt_latest.pt \
  --npz-dir data/npz/bones_seed_g1 \
  --clip-list data/npz/bones_seed_g1/subset2000.txt \
  --num-envs 1024
```

**通过**（按目标口径）：
- 论文口径 BONES：`mean_norm_return ≥ 0.85`，失败率 ≤ 5%；
- 12GB 入门：`≥ 0.80`，失败率 ≤ 8%；
- 单 clip/LAFAN1 入门：`≥ 0.60`。

**必须同时报告**：数据版本、观测口径（是否 anchor）、环境数、训练时长、失败定义。没有这些上下文的 0.9 没有意义。

### L5 · 可视化/部署一致性

```bash
# 无 GPU 渲染冒烟（3 秒）
MUJOCO_GL=egl uv run --group render python scripts/render_rollout.py \
  --ckpt weights/policy_getup_260k.pt \
  --npz data/npz/bones_seed_g1/combined_demo.npz \
  --start 0 --steps 150 --no-titles --out /tmp/render_smoke.mp4
```

**通过**：
- 视频能解码，帧数/时长与 `--steps/fps` 一致；
- 画面中机器人与参考 ghost 可见；
- 报告 JSON 的 `mean_root_error_m` 与 benchmark 同量级。

**部署对齐**（可选）：ONNX 与 PyTorch 同输入输出 `allclose(atol=1e-4)`；详见 [09](09-deployment.md)。

---

## 4. 智能体闭环：Plan → Act → Verify → Record

### 4.1 每轮循环

```text
1. 读状态：git log -10 / git status / docs/12 台账
2. 选任务：找第一个 todo/doing，确认依赖与写范围
3. 写计划：任务卡（目标、输入、命令、通过阈值、回滚）
4. 执行：小步命令；先 1 条 clip / 32 env，再放大
5. 验证：跑门禁命令；保存日志/指标/产物
6. 记录：更新台账 + run card + git commit
7. 复盘：如果失败，记录「现象 → 根因 → 修复 → 防再发」
```

### 4.2 任务卡模板

```markdown
### T-<id> · <一句话目标>
- 状态：todo / doing / done / blocked
- 依赖：<task ids / 数据 / 权重>
- 写范围：src/... / scripts/... / docs/...
- 输入：<数据版本、commit、配置>
- 命令：<可复制的完整命令>
- 通过阈值：<量化>
- 产物：<路径>
- 回滚：<git revert / 删除哪个文件>
```

### 4.3 Run card 模板（每次训练/评测必填）

```yaml
run: bones_seed_12h
commit: <7 位 hash>
date: 2026-11-26
data: BONES-SEED g1 142,220 clips / 287.6h / 50Hz
observation: paper (no anchor)
envs: 256
batch: 256
horizon: 32
gpu: 12GB
wall_clock_h: 12.0
world_model_nse8: 0.0040
train_return: 0.818
eval:
  protocol: Appendix-F
  clips: 200
  mean_norm_return: 0.8170
  failed: 7
notes: <偏离/异常/下一步>
```

### 4.4 断点续跑协议

```text
恢复后：
1. git log --oneline -10      # 最近提交到哪
2. git status                 # 有没有半成品
3. 读 docs/12 台账             # 第一个未完成步骤
4. 验证该步骤产物是否完整      # 文件/权重/数据/日志
5. 从该步骤继续；每完成一步更新台账 + commit
```

**判定**：
- `done` = 已完成 + 已提交 + 有验证记录 → 跳过；
- `doing` = 先验证产物完整性，再续；
- `todo` = 从这里开始；
- `blocked` = 写清阻塞条件、已尝试方案、需要谁提供什么。

---

## 5. 分工与写范围（多智能体/多人协作）

| 角色 | 责任 | 写范围 | 不写 |
|---|---|---|---|
| Lead | 拆任务、审关键 diff、跑集成测试、汇总 | `docs/01`、`docs/03`、`docs/12`、README | 具体实验代码 |
| Env | 环境、GPU、依赖、Docker、CI | `pyproject.toml`、`uv.lock`、`.github/`、`docs/04` | 训练算法 |
| Data | 下载、转换、过滤、紧凑库 | `scripts/data/`、`data/`（不入库）、`docs/05` | 网络/损失 |
| Sim | 环境、命令、观测、奖励、FK | `src/supermimic/envs/`、`kinematics/`、`tests/` | 训练循环 |
| Train | 世界模型、想象、BPTT、评测 | `src/supermimic/world_model/`、`imagination/`、`training/`、`eval/` | 文档总索引 |
| QA | 红队、复现、指标审计 | `docs/appendix/review-log.md`（只读代码） | 任何 `src/` |

**规则**：
1. 一个任务只改一个写范围；跨范围先拆任务。
2. 依赖用 `blocked_by` 串联，不并行改同一文件。
3. 任何「数字」必须带 run card；任何「结论」必须带对照。
4. 合并前跑 L0–L2；涉及数据/训练再跑 L3–L4。

---

## 6. 风险登记（本项目实际遇到的）

| # | 风险 | 触发条件 | 缓解 |
|---|---|---|---|
| R1 | GPU 不可见 | 容器/命名空间无 `/dev/nvidia*` | 先跑 `nvidia-smi`/`torch.cuda`；用 Docker `--gpus all` 或换机器 |
| R2 | 12GB 显存不够 | 4096 env / 4096 batch | 降 env 256、batch 256；必要时 H 32→16 |
| R3 | 数据下载失败 | HF 大文件 TLS/断点续传问题 | 镜像、`hf download`、curl/aria2 签名 URL、分卷校验 |
| R4 | 数据格式不对 | fps、四元数顺序、字段缺失 | 先跑 1 条样本 + FK 对拍；再全量 |
| R5 | 世界模型发散 | lr 太大、状态未归一化、窗口跨 clip | 降 lr、检查 scale、固定 k 窗口 |
| R6 | 训练回报不涨 | 观测/目标维度错、奖励符号错、动作缩放错 | 用 zero/random 基线 + 单 clip 过拟合测试 |
| R7 | 评测不可比 | 观测口径/数据/环境数不同 | run card 必填；分口径列表 |
| R8 | 可视化与权重不一致 | 用了旧 ckpt/旧 config | 视频报告写 ckpt hash/iteration；同脚本加载 |
| R9 | 许可/合规 | 数据/权重再分发 | 只发代码 + policy-only 权重；数据给链接；NOTICE |
| R10 | 文档漂移 | 代码改了文档没改 | CI 跑 sanitize/lint；PR 模板要求更新文档 |

---

## 7. Definition of Done

一个任务算完成，必须同时满足：

- [ ] 代码/文档改动已提交，commit message 说明「为什么」；
- [ ] 至少一条可复制命令能复现结果；
- [ ] 量化指标已记录（run card 或测试输出）；
- [ ] 与基线/旧版本对照（如果声称变好）；
- [ ] 相关文档/索引已更新；
- [ ] 没有新增敏感信息（路径、token、邮箱、内网 IP）；
- [ ] 回滚方式明确（revert 哪个 commit / 删除哪个文件）。

---

## 8. 案例：本仓库实际怎么走的

| 阶段 | 实际发生 | 教训 |
|---|---|---|
| 0 | 宿主机 GPU 在会话内不可见；Docker `--gpus all` 可见 | 先验证访问路径，别先装环境 |
| 1 | uv + 12GB 单卡；mjlab 锁 3.16；`uv sync` 两次网络失败后重试成功 | 缓存可续传；锁文件比「最新版」重要 |
| 2 | BONES 分卷下载/解包/142k CSV→npz（89GB）；建 6.9GB 紧凑库 | 先 1 条样本转换 + FK 对拍，再全量 |
| 3 | LAFAN1 2h → BONES 12h → resume 12h；12GB 只能 256 env | 世界模型先达标，再堆 actor 经验 |
| 4 | Appendix-F 200/2000 子集；viser 三路；CPU 渲染组合动作 | 评测口径写进 run card；视频与权重绑定 |
| 5 | policy-only 导出、脱敏、开源分支、CI/模板 | 权重 35.6MB 可直接发；全量 ckpt 走 HF |

---

## 9. 复用到新机器人/新任务

把本工作流套到新本体时，按这个顺序改：

1. **资产**：MJCF/URDF、关节顺序、默认姿态、PD 增益、动作 scale；
2. **状态/动作维度**：`REF_DIM`、`GOAL_FEAT_DIM`、策略输入/输出、critic 输入；
3. **FK/奖励**：可微 FK 与 MuJoCo 对拍；奖励项与锚点body；
4. **数据**：重定向到新本体；50Hz；字段与 body_names 对齐；
5. **环境**：mjlab 配置、终止阈值、重置噪声、域随机化；
6. **训练**：先用 1 条 clip 过拟合，再上多 clip；
7. **评测**：同一协议、同一失败定义、同一基线；
8. **可视化**：新本体的 ghost/相机/尺度。

> 经验：**维度/顺序/单位**是跨本体复现的 80% bug 来源。每改一处，先跑 FK/解析头对拍，再训练。

---

## 10. 模板文件

- 任务卡/run card：见本文 §4。
- Issue/PR 模板：`.github/ISSUE_TEMPLATE/`、`.github/PULL_REQUEST_TEMPLATE.md`。
- 提交规范：`CONTRIBUTING.md`。
- 开源发布流程：`docs/10-open-source-playbook.md`。
- 状态台账：`docs/12-development-log.md`。
