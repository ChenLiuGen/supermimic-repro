# 04 · 环境构建：uv、MuJoCo Warp、无头渲染

> **目标**：在一台 Linux + NVIDIA GPU 的机器上，从零到「能训练、能回放、能无 GPU 渲染视频」。
> **原则**：锁定版本、先冒烟再放大、所有命令可复制。

---

## 1. 版本矩阵（本仓库验证过的组合）

| 组件 | 版本 | 说明 |
|---|---|---|
| OS | Linux x86_64 | 已在 Ubuntu 22.04/24.04 上验证 |
| Python | **3.12** | `requires-python = ">=3.12,<3.13"` |
| 包管理 | uv ≥ 0.8 | 官方推荐；`uv.lock` 锁定 |
| PyTorch | 2.14.1 + cu130 | 由 mjlab 的 CUDA extra 决定 |
| MuJoCo | 3.16.0 | CPU 侧模型/渲染 |
| MuJoCo Warp | 3.16.0 | GPU 训练后端 |
| warp-lang | 1.18.0 | CUDA kernel |
| mjlab | commit `8bb2bc9` | 通过 git 依赖固定；版本号字段 1.6.0，但不是 PyPI 的 1.6.0 |
| viser | 由 mjlab 依赖 | 浏览器可视化 |
| imageio / imageio-ffmpeg | ≥2.37 / ≥0.5 | 仅 `render` group 需要 |
| Pillow | ≥10 | 视频文字叠加 |

> ⚠️ 官方 SuperMimic 仓库后来迁到 MuJoCo 4.x 线；本仓库固定在 3.16。**不要**把 `mujoco`/`mujoco-warp` 手动升到 4.x，否则与 mjlab 锁不匹配。

---

## 2. 最小安装

```bash
# 1) 安装 uv（如果还没有）
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2) 克隆并同步
git clone https://github.com/YOUR_GITHUB_USER/supermimic-repro.git
cd supermimic-repro
uv sync

# 3) 可选：无 GPU 渲染依赖
uv sync --group render
```

`uv sync` 会：
- 安装受管 Python 3.12；
- 从 `uv.lock` 安装 torch cu130、MuJoCo、Warp、mjlab；
- 创建 `.venv/`。

### 2.1 如果 `import mujoco` 报找不到 `libmujoco.so`

某些搬移过的 venv 不会把 `site-packages/mujoco` 加进动态库搜索路径：

```bash
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/mujoco${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

把它写进 `~/.bashrc` 或项目 `env.sh` 均可。验证：

```bash
uv run python -c "import mujoco; print(mujoco.__version__)"
```

### 2.2 如果系统 `PYTHONPATH` 里有 ROS/其它 Python 的包

pytest/uv 可能加载到不兼容插件而崩溃。所有命令前加：

```bash
env -u PYTHONPATH uv run ...
```

---

## 3. 验证 GPU 与仿真栈

```bash
uv run python - <<'PY'
import sys, torch, mujoco, warp, mjlab
print("python ", sys.version.split()[0])
print("torch  ", torch.__version__, "cuda:", torch.cuda.is_available())
print("mujoco ", mujoco.__version__)
print("warp   ", warp.__version__)
print("mjlab  ", getattr(mjlab, "__version__", "ok"))
if torch.cuda.is_available():
    print("gpu    ", torch.cuda.get_device_name(0))
    print("vram   ", torch.cuda.get_device_properties(0).total_memory / 1e9, "GB")
PY
```

**期望**：`cuda: True`；mujoco 3.16.x；warp 1.18.x。

### 3.1 用最小环境测试 mjlab

```bash
uv run python - <<'PY'
# 用 mjlab 的 G1 资产编译一次模型，不启动训练
import mujoco
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import Entity
m = Entity(get_g1_robot_cfg()).compile()
print("nq/nv/nu:", m.nq, m.nv, m.nu)
PY
```

**期望**：`nq/nv/nu: 36 35 29`。

### 3.2 冒烟训练

```bash
uv run sm-train --run-name smoke --data.npz-dir data/npz/lafan1 \
  --env.num-envs 32 --policy-trainer.batch-size 32 --schedule.max-hours 0.1
```

没有 LAFAN1 时，先看 [05-data-pipeline](05-data-pipeline.md) 的最小子集，或只验证环境构造（`--data.npz-dir` 指向任意含 npz 的目录）。

---

## 4. 无头渲染（无显示器 / 无 GPU）

`scripts/render_rollout.py` 用 CPU MuJoCo + EGL/OSMesa 离屏渲染，不需要 CUDA/显示器。

```bash
# EGL（Mesa 或 NVIDIA 均可；无 GPU 时 Mesa 走 llvmpipe）
export MUJOCO_GL=egl

# 快速冒烟：3 秒
uv run --group render python scripts/render_rollout.py \
  --ckpt weights/policy_getup_260k.pt \
  --npz data/npz/bones_seed_g1/combined_demo.npz \
  --start 0 --steps 150 --no-titles \
  --out videos/_smoke.mp4
```

如果 EGL 初始化失败：

```bash
export MUJOCO_GL=osmesa
# 需要系统 libOSMesa（Ubuntu: libosmesa6）或 Mesa 的软件渲染
```

**渲染分辨率**：脚本会把 `model.vis.global_.offwidth/offheight` 设为输出尺寸，支持到 1920×1080；CPU 渲染 960×540 约 10–20 fps。

---

## 5. Docker / 容器（可选）

训练需要 GPU 时，容器是最稳的隔离方式。最小 `Dockerfile` 思路：

```dockerfile
FROM nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates libegl1 libosmesa6 && rm -rf /var/lib/apt/lists/*
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /workspace
COPY . .
RUN uv sync --group render
CMD ["bash"]
```

构建/运行：

```bash
docker build -t supermimic-repro .
docker run --rm -it --gpus all -v "$PWD/data:/workspace/data" supermimic-repro
```

> 如果宿主 GPU 在 DSH 会话内不可见、但 Docker 可见，用容器跑训练；渲染仍可在宿主 CPU 做。

---

## 6. 数据与磁盘

| 产物 | 规模 | 说明 |
|---|---|---|
| BONES-SEED G1 CSV（142,220 条） | ~49 GB | 原始 120Hz CSV |
| 50Hz npz（142,220 条） | ~89 GB | 训练输入 |
| 紧凑 fp16 库 | ~6.9 GB | `build_library.py` 产物 |
| 全量训练 checkpoint | ~224 MB/个 | 含 WM/critic/优化器 |
| policy-only | ~35.6 MB | 发布用 |
| LAFAN1 npz | ~几十 MB | 40 条 |

建议至少预留 **200 GB** 空闲磁盘（数据 + 库 + 若干 checkpoint + 日志）。12GB 显存训练时内存不是瓶颈，但建库/转换会吃 RAM。

---

## 7. 网络与镜像

- PyPI 默认即可；中国网络可设 `UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple`（不改仓库配置）。
- Hugging Face 大文件建议 `hf download` + 断点续传；必要时用镜像 `HF_ENDPOINT=https://hf-mirror.com`。
- 代理环境：只保留 `http_proxy/https_proxy`，不要设 `ALL_PROXY=socks://`（会让 httpx/hf 报错）。
- GitHub 克隆失败时，检查 DNS/代理；mjlab 是 git 依赖，`uv sync` 需要能访问 GitHub。

---

## 8. 排错表

| 现象 | 根因 | 修复 |
|---|---|---|
| `OSError: libmujoco.so.3.16.0: cannot open shared object file` | venv 搬移/动态库路径 | 设 `LD_LIBRARY_PATH` 到 `.venv/.../mujoco` |
| `torch.cuda.is_available() == False` | 驱动/容器没透传 GPU | `nvidia-smi`；`docker run --gpus all`；换机器 |
| `CUDA out of memory` | env/batch 太大 | `--env.num-envs 256`、`--policy-trainer.batch-size 256`；再降 H=16 |
| `warp` 编译 kernel 失败 | CUDA 版本/驱动不匹配 | 用锁定的 cu130 轮子；不要混装系统 CUDA |
| 训练第一步就 `clip_end` | 参考动作 fps/字段不对 | 打印 `fps`、`joint_pos.shape`；用 `csv_to_npz_batch.py` 重转 |
| 世界模型 loss NaN | lr 太大/状态未归一化/坏样本 | 降 lr；检查 `err_scale/out_scale`；过滤 NaN npz |
| 多卡每张卡都占 GPU 0 | MuJoCo Warp 总用第一张可见卡 | 用 `torchrun` 且按 rank 设 `CUDA_VISIBLE_DEVICES`（`scripts/train.py` 已处理） |
| 渲染全黑/崩溃 | EGL 上下文 / 零长度 ghost | `MUJOCO_GL=egl`；升级到本仓库脚本（已跳过零长度胶囊） |
| pytest 崩溃 | `PYTHONPATH` 带入其它 Python 包 | `env -u PYTHONPATH` |
| 视频编码失败 | 没装 `imageio-ffmpeg` | `uv sync --group render` |

---

## 9. 环境验收清单

- [ ] `uv --version` 有输出
- [ ] `uv sync` 成功，`.venv` 存在
- [ ] `import torch/mujoco/warp/mjlab` 全通过
- [ ] `torch.cuda.is_available() == True`（训练）
- [ ] G1 模型 `nq/nv/nu = 36/35/29`
- [ ] 32 env 冒烟训练不 OOM/NaN
- [ ] `MUJOCO_GL=egl` 下 `render_rollout.py` 能生成 3 秒 MP4
- [ ] `env -u PYTHONPATH uv run pytest -q tests/test_g1_fk.py` 通过

全部通过后再进入 [05 数据](05-data-pipeline.md)。
