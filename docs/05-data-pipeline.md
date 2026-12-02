# 05 · 数据管线：从一段动捕到可训练的动作库

> **一句话**：数据管线把「人体/机器人的原始动作」变成「50Hz、带刚体位姿、能被 mjlab 环境直接加载的 `motion.npz`」，再打包成常驻显存的紧凑动作库。
> 这条链路是复现里最容易被低估的工程量：训练代码只吃 `.npz`，但 `.npz` 之前有下载、解包、重定向、过滤、重采样、校验。

---

## 1. 数据源与许可

| 数据 | 入口 | 规模 | 用途 | 许可/注意 |
|---|---|---|---|---|
| **BONES-SEED（G1）** | HF `bones-studio/seed`，`g1.tar.gz` | 142,220 条 / 287.6h（本仓库实测，120fps CSV） | 论文主训练数据 | 需接受数据集条款；不随本仓库分发 |
| BONES-SEED（SMPL） | HF `nvidia/GEAR-SONIC`，`bones_seed_smpl/` | 131,455 段 SMPL | 原始人体动作，可自建重定向 | 需自行重定向到 G1 |
| **LAFAN1（G1 重定向）** | HF `lvhaidong/LAFAN1_Retargeting_Dataset` | 40 条 / 2.45h（30fps CSV） | 快速冒烟、论文 Fig. 4 对照 | 社区重定向版；引用 LAFAN1 |
| 合成动作 | `scripts/make_synthetic_motion.py`（本仓库未附带） | 任意 | 单测/冒烟 | 仅用于管线验证 |

> 论文使用的是**过滤后**的 129,514 条 / 264.56h。本仓库 12GB 实验为了省事直接用了 142,220 条 / 287.6h；如果要做严格论文对照，请跑 `filter_bones_seed.py` 并使用 manifest。

---

## 2. 术语：clip、motion、motion.npz、紧凑库

### 2.1 clip

**一个 clip = 一段固定时长的参考运动**，通常是一个 `.npz` 文件，50Hz。命名自带语义：

```text
dance_basic_chaines_180_R_fast_002__A307
= 动作(dance·chaines) · 180° · 右 · 快 · 序号 · 演员 ID
```

### 2.2 motion

**motion = 时间序列的全身姿态**：

```text
M = { (t_k, root_pos_k, root_quat_k, joint_pos_k, joint_vel_k) }, k = 0..N-1
```

在数据里就是 clip 的数组；在机器人里就是给跟踪策略的**参考轨迹**。

> 日常讨论常把 clip 和 motion 混用。本文约定：**clip = 具体 npz 文件，motion = 抽象轨迹**。

### 2.3 四种表示

| 表示 | 关键字段 | 谁用 | 分辨率 |
|---|---|---|---|
| SMPL 参数 | `pose_aa (N,72)`、`transl (N,3)`、`smpl_joints (N,24,3)` | 原始人体动作 | 24 关节 |
| robot_filtered | `dof (N,29)`、`root_trans_offset (N,3)`、`root_rot (N,4 xyzw)`、`pose_aa (N,30,3)` | SONIC 重定向产物 | G1 29 关节 |
| **motion.npz** | `joint_pos (N,29)`、`joint_vel`、`body_pos_w (N,30,3)`、`body_quat_w (N,30,4 wxyz)`、速度、`joint_names`、`body_names`、`fps` | **本仓库训练输入** | G1 29 关节，50Hz |
| 紧凑库 `.pt` | `ref (M,71)` fp16 + `names/starts/lengths` | 训练加速 | 71 维状态/帧 |

### 2.4 motion.npz 的完整 schema

| 字段 | 形状 | 含义 |
|---|---|---|
| `joint_pos` | (N,29) | G1 关节角（rad），顺序与 `g1.xml` 一致 |
| `joint_vel` | (N,29) | 关节角速度（rad/s） |
| `body_pos_w` | (N,30,3) | 30 个刚体的世界位置 |
| `body_quat_w` | (N,30,4) | 刚体姿态，**wxyz** |
| `body_lin_vel_w` | (N,30,3) | 刚体线速度 |
| `body_ang_vel_w` | (N,30,3) | 刚体角速度 |
| `joint_names` | (29,) | 关节名 |
| `body_names` | (30,) | 刚体名（含 `pelvis`） |
| `fps` | (1,) | 50 |

`pelvis` 是 root body；`body_pos_w[:, pelvis_idx]` 就是根位置。

---

## 3. BONES-SEED 全流程

### 3.1 下载

先接受 HF 数据集的条款并登录（不要把 token 写进仓库）：

```bash
pip install -U "huggingface_hub[cli]"
hf auth login          # 交互式粘贴 token；或 export HF_TOKEN=...
hf download bones-studio/seed g1.tar.gz --repo-type dataset --local-dir data/bones_studio
```

网络受限时：

```bash
export HF_ENDPOINT=https://hf-mirror.com
# 或使用 curl/aria2 对签名 URL 断点续传；注意 302 重定向会让 -C - 失效
```

### 3.2 解包

```bash
mkdir -p data/bones_seed_g1
cd data/bones_studio
cat g1.tar.gz.part_* | tar -xzf - -C ../bones_seed_g1   # 如果是分卷
# 单文件则：tar -xzf g1.tar.gz -C ../bones_seed_g1
```

产物：`data/bones_seed_g1/g1/csv/*.csv`（约 142,220 个，49GB）。

### 3.3 CSV → 50Hz npz

```bash
uv run python scripts/data/csv_to_npz_batch.py \
  --input-dir data/bones_seed_g1/g1/csv \
  --output-dir data/npz/bones_seed_g1 \
  --input-fps 120 \
  --output-fps 50 \
  --workers 16
```

**它会做**：
- 读 G1 CSV（关节角 + 刚体位姿，厘米/角度或米/弧度，按文件头）；
- 30/120 → 50Hz 重采样；
- 四元数 slerp（本仓库自己的向量化实现，与 scipy 一致到 1e-9；mjlab 旧版 `csv_to_npz` 在相邻帧几乎相同时会提前返回，导致姿态滞后一帧）；
- 有限差分求速度；
- 写 `motion.npz`。

**先跑 3 条再全量**：

```bash
uv run python scripts/data/csv_to_npz_batch.py \
  --input-dir data/bones_seed_g1/g1/csv \
  --output-dir data/npz/bones_seed_g1 \
  --input-fps 120 --limit 3
```

**校验**：

```bash
uv run python - <<'PY'
import numpy as np, glob
f = sorted(glob.glob("data/npz/bones_seed_g1/*.npz"))[0]
d = np.load(f)
for k in d.files:
    print(k, d[k].shape, d[k].dtype)
print("fps", d["fps"], "finite", all(np.isfinite(d[k]).all() for k in d.files if d[k].dtype.kind == "f"))
print("quat norm", np.linalg.norm(d["body_quat_w"], axis=-1).min(), np.linalg.norm(d["body_quat_w"], axis=-1).max())
PY
```

### 3.4 名字/可行性过滤（可选，论文口径）

```bash
uv run python scripts/data/filter_bones_seed.py \
  --npz-dir data/npz/bones_seed_g1 \
  --workers 24
```

产物：`manifest_filtered.csv`（`name, frames, keep, reason`）。

论文口径：`142,220 → 名称过滤 129,667 → 可行性过滤 129,514`。本仓库 12GB 结果**没有**跑这一步，直接用了 142,220；如果要严格对照论文，训练时加 `--data.manifest .../manifest_filtered.csv`。

### 3.5 建紧凑库

```bash
uv run python scripts/data/build_library.py \
  --npz-dir data/npz/bones_seed_g1 \
  --out data/library/bones_seed_compact.pt \
  --workers 16
```

产物：约 **6.9GB fp16**，142,220 条 / 51.5M 帧。库只存 71 维状态/帧：

```text
[root_pos(3), root_quat(4), joint_pos(29), root_lin_vel_w(3), root_ang_vel_w(3), joint_vel(29)]
```

tracked-body 状态和目标特征在训练时用可微 FK 在线算，省显存。

**校验**：

```bash
uv run python - <<'PY'
import torch
p = torch.load("data/library/bones_seed_compact.pt", map_location="cpu", weights_only=False)
print(p["ref"].shape, p["ref"].dtype, len(p["names"]), p["starts"][:3], p["lengths"][:3])
print("hours", p["ref"].shape[0] / 50 / 3600)
PY
```

---

## 4. LAFAN1 快速路径

LAFAN1 40 条已重定向到 G1，30fps CSV。目录结构可能是 `g1/*.csv`：

```bash
uv run python scripts/data/csv_to_npz_batch.py \
  --input-dir data/lafan1/g1 \
  --output-dir data/npz/lafan1 \
  --input-fps 30 --output-fps 50 --workers 8
```

校验 40 条、2.45h：

```bash
uv run python - <<'PY'
import glob, numpy as np
fs = glob.glob("data/npz/lafan1/*.npz")
frames = sum(np.load(f)["joint_pos"].shape[0] for f in fs)
print(len(fs), "clips", frames / 50 / 3600, "h")
PY
```

---

## 5. 组合动作（walk → jog → dance → jump）

### 5.1 为什么要组合

单 clip 只能验证「跟一段」；组合动作验证：
- 策略能否在不同动作分布间切换；
- 参考动作拼接处的空间/朝向连续性；
- 长时序漂移和失败模式。

### 5.2 构建

```bash
uv run python scripts/make_combined_demo.py \
  --npz-dir data/npz/bones_seed_g1 \
  --clips Turn_Start_Walk_0090_001__A017,jog_arc_cw_loop_001__A045,dance_basic_chaines_180_R_fast_002__A307,Jump_002__A017 \
  --out data/npz/bones_seed_g1/combined_demo.npz \
  --yaw-align --blend-frames 25
```

两种模式：

| 模式 | 行为 | 适用 |
|---|---|---|
| 默认（仅 xy 平移） | 把每段起点平移到前段终点；朝向不处理 | 复现论文式「硬拼接」、暴露问题 |
| `--yaw-align` | 旋转每段，使起始 yaw 对齐前段结束 yaw | 让连续参考在朝向上可用 |
| `--blend-frames N` | 新段前 N 帧与旧段末帧交叉淡化（关节角/刚体位置/quat slerp） | 减轻边界姿态突变；不是物理一致的过渡 |

**实测**（get-up 260k 策略，CPU MuJoCo，连续 6134 帧）：

| 组合 | 平均根误差 | 末帧根误差 | 是否摔倒 |
|---|---|---|---|
| 仅 xy 硬拼接 | 1.73 m | 4.31 m | 未摔，但 walk→jog 边界航向跳变导致大漂移 |
| yaw 对齐 + 25 帧混合 | **0.215 m** | 0.672 m | 未摔 |

> 结论：**yaw 对齐 + 混合**能显著改善连续跟踪；但长时序仍有累积漂移（策略无全局状态估计）。演示视频按段重置，以展示每段的最佳跟踪；连续 2 分钟结果作为「长期漂移」实验记录。

### 5.3 回放/渲染

```bash
# 交互
uv run python scripts/play.py --ckpt weights/policy_getup_260k.pt \
  --npz-dir data/npz/bones_seed_g1 --clips combined_demo --viewer viser

# 无 GPU 渲染（按段）
MUJOCO_GL=egl uv run --group render python scripts/render_rollout.py \
  --ckpt weights/policy_getup_260k.pt \
  --npz data/npz/bones_seed_g1/combined_demo.npz \
  --segments docs/assets/combined_demo_segments.json \
  --out videos/combined_actions.mp4
```

---

## 6. 数据卡（每次训练/评测填）

```yaml
data_card:
  source: BONES-SEED G1 / LAFAN1
  revision: <HF revision or archive sha256>
  raw_count: 142220
  filtered_count: 129514        # or null
  hours: 287.6
  fps_raw: 120
  fps_train: 50
  fields: [joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w]
  joints: 29
  bodies: 30
  library: data/library/bones_seed_compact.pt
  library_gb: 6.9
  checks:
    finite: true
    quat_norm: [0.999, 1.001]
    root_height_range_m: [0.6, 1.0]
  license: BONES-SEED terms; not redistributed
```

---

## 7. 常见问题

| 现象 | 原因 | 修复 |
|---|---|---|
| 训练第一步 `clip_end` | fps 字段不对 / 只有 1 帧 | `csv_to_npz_batch.py --input-fps` 选对；检查 `fps` |
| 机器人姿态整体旋转 90° | 四元数 xyzw/wxyz 混了 | 输入若是 xyzw，先转 wxyz |
| 关节顺序错 | CSV 列顺序不是 g1.xml 顺序 | 用 `joint_names` 对齐；不要按列号猜 |
| 速度爆炸 | 差分前没重采样 / dt 用错 | 先重采样到 50Hz，再 `np.gradient(..., 1/50)` |
| 紧凑库加载 OOM | fp32 库太大 | 用 `build_library.py` 的 fp16 输出 |
| 组合动作边界踉跄 | 只做 xy 平移 | 加 `--yaw-align --blend-frames 25` |

---

## 8. 下一步

数据就绪后，进入 [06-training](06-training.md)：先 LAFAN1 冒烟，再 BONES 全量。
