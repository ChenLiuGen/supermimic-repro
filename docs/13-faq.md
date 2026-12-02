# 13 · FAQ 与排错

> 按「装不上 → 跑不动 → 训不好 → 评不准 → 放不出 → 发不出」排序。每条给现象、根因、修复、验证。

---

## A. 安装 / GPU

### A1. `OSError: libmujoco.so.3.16.0: cannot open shared object file`

**根因**：venv 被搬移/复制，动态链接器找不到 `site-packages/mujoco`。
**修复**：

```bash
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/mujoco${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
uv run python -c "import mujoco; print(mujoco.__version__)"
```

### A2. `torch.cuda.is_available() == False`

**排查**：

```bash
nvidia-smi
python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"
```

- 驱动/容器没透传 → `docker run --gpus all` 或换机器；
- 装了 CPU 版 torch → 用锁定的 cu130 轮子，不要 `pip install torch` 覆盖；
- WSL/容器 → 确认 `/dev/nvidia*` 存在。

### A3. `uv sync` 很慢/失败

- 首次要下 torch cu130（数 GB），正常；
- 网络问题：设 `UV_DEFAULT_INDEX` 镜像，但不要改 `uv.lock` 的来源；
- 失败后重试即可（缓存续传）；
- `mjlab` 是 git 依赖，必须能访问 GitHub。

### A4. `pytest` 一启动就崩

系统 `PYTHONPATH` 带入了其它 Python 版本的包（常见 ROS）：

```bash
env -u PYTHONPATH uv run pytest -q
```

### A5. `import mjlab` 报版本/API 错误

本仓库锁 mjlab commit `8bb2bc9`；如果你手动装了 PyPI 的 mjlab 1.6.0，API 不一致。删掉 `.venv` 重新 `uv sync`。

---

## B. 数据 / 环境

### B1. 训练第一步就结束（`clip_end`）

**根因**：参考动作只有 1 帧、fps 字段不对、或 `joint_pos` 形状不对。
**修复**：

```bash
uv run python - <<'PY'
import numpy as np
d = np.load("data/npz/.../clip.npz")
print({k: d[k].shape for k in d.files})
print("fps", d["fps"])
PY
```

用 `csv_to_npz_batch.py` 重转，确认 `--input-fps`（LAFAN1 30，BONES 120）。

### B2. 机器人姿态整体转了 90°/镜像

四元数顺序混了：motion.npz 要求 **wxyz**；如果源是 xyzw，先转换。

### B3. 关节顺序错/动作乱飞

必须按 `joint_names` 对齐到 G1 的 29 关节；不要按 CSV 列号猜。渲染脚本里还要区分**关节顺序**和**执行器顺序**。

### B4. 紧凑库加载 OOM

用 `build_library.py` 的 fp16 输出（约 6.9GB），不要用 fp32。

### B5. 组合动作边界踉跄

默认只做 xy 平移；加：

```bash
--yaw-align --blend-frames 25
```

仍然漂移是策略没有全局状态估计，属于已知局限。

---

## C. 训练

### C1. `CUDA out of memory`

按顺序降：

```text
--env.num-envs 256 → 128 → 64
--policy-trainer.batch-size 256 → 128
--wm-trainer.batch-size 2048 → 1024
--policy-trainer.horizon 32 → 16
```

### C2. loss NaN / 世界模型发散

- 降 lr（`--wm-trainer.lr`、`--policy-trainer.lr`）；
- 检查坏样本（NaN/Inf npz）；
- 检查 `err_scale/out_scale` 是否被改；
- 检查窗口是否跨 clip（`clip_end` 边界）。

### C3. 训练回报不涨

- 用 1 条 clip 过拟合测试：如果 1 条都学不会，优先查观测/动作/奖励；
- 检查 `--env.anchor-obs` 与 ckpt 配置一致；
- 看 `imag_survival_H`：长期 <0.5 说明想象在摔；
- 看 `wm/online_nse_8step`：>0.02 说明世界模型不准。

### C4. 多卡每张卡都占 GPU 0

MuJoCo Warp 总用第一张可见卡。用 `torchrun`，并让 `scripts/train.py` 按 `LOCAL_RANK` 设 `CUDA_VISIBLE_DEVICES`（已处理）。不要手动 `CUDA_VISIBLE_DEVICES=0,1` 再让每个 rank 自己选。

### C5. 训练速度突然慢 10×

MuJoCo Warp 的 solver/line-search 溢出 printf 没关。本仓库的 `QuietSimulationCfg` 已处理；如果你改过 sim 配置，确认 `warn_overflow=0` 在 `put_model` 后、图捕获前设置。

### C6. 续训后回报掉了

- 回放池不保存，前 40 步重新填充；短时间波动正常；
- 学习率/优化器状态是否加载；
- `bin_return/bin_memory` 是否恢复（影响重置分布）；
- 数据/观测口径是否与首轮一致。

---

## D. 评测

### D1. 评测回报和训练回报差很多

正常：训练用 return-based 复位（难例多），评测是整条 clip；看 benchmark，不看训练日志。

### D2. 同一 ckpt 两次评测不一样

- 是否用了不同 clip 列表/子集；
- 是否开了噪声/DR；
- 浮点/驱动差异（CUDA/cuDNN）可能有 1e-3 级差异；
- 多卡评测的 clip 分配可能不同，但汇总应一致。

### D3. 失败率和论文差 200×

论文 0.019%，本仓库 3.8%。主要原因：数据未过滤、环境数 256 vs 4096、目标 680 vs 640、无全局状态估计。见 [07-evaluation](07-evaluation.md) §6。

### D4. `clip_end` 算不算失败

不算。它是 `time_out=True`；失败只统计根高/倾角终止。

---

## E. 回放 / 渲染

### E1. `play.py` 起不来（无显示器）

用 `--viewer viser`，浏览器打开 `http://localhost:8080`。

### E2. viser 打不开/端口占用

`--viewer viser` 默认 8080；换端口看 mjlab viewer 参数，或先关占用进程。

### E3. `render_rollout.py` 全黑/段错误

- `MUJOCO_GL=egl`；不行换 `osmesa`；
- 用本仓库脚本（已处理零长度 ghost、Renderer 顺序）；
- 确认 `imageio-ffmpeg` 已装。

### E4. 视频里 ghost 和机器人完全重合，看不到蓝色

跟踪好时正常；看机器人边缘的蓝色描边。想看差异，选漂移大的片段（dance/jump 后段）或关掉 `--no-ghost`。

### E5. 视频太大

- 降分辨率/帧率/时长；
- CRF 26 重编码；
- GIF 只取 5–8 秒。

### E6. 渲染很慢

CPU 渲染 960×540 约 10–20fps；1080p 更慢。用 `--fps 25`、`--steps` 限制长度，或只在需要时渲染。

---

## F. 开源 / GitHub

### F1. push 被拒（大文件）

```bash
find . -path ./.git -prune -o -type f -size +50M -print
```

>100MB 用 Git LFS 或 Release/HF；不要把 `data/`、`logs/`、全量 ckpt 提交。

### F2. GitHub Actions 失败

- `lint`：先本地 `uvx ruff check .`；
- `sanitize`：`python scripts/check_sensitive.py --root .`；
- 训练/评测不在 hosted runner 跑（无 GPU）。

### F3. README 里的 GIF 不显示

- 路径大小写/相对路径；
- GIF 是否真的提交（`git ls-files docs/assets`）；
- 文件 >10MB 可能加载慢。

### F4. 视频在 GitHub 不自动播放

GitHub Markdown 不自动播 MP4；用 GIF 做 hero，MP4 给链接/Release/Pages。

### F5. 如何替换占位符

```bash
rg -n 'YOUR_GITHUB_USER|YOUR_HF_USER' .
# 替换后确认没有残留
```

---

## G. 结果 / 许可

### G1. 为什么不能声称复现了论文 0.90

因为数据/环境数/目标维度/训练算力都不同；正确说法见 [07-evaluation](07-evaluation.md) §6。

### G2. 权重可以商用吗

代码 MIT；权重在 BONES-SEED 上训练，受其条款约束；商用前核对数据许可，不要默认 MIT 覆盖权重。

### G3. 可以再分发 BONES-SEED 吗

不要。给下载入口和许可链接，不随仓库分发数据。

### G4. 论文图/PDF 可以放进仓库吗

不建议。链接 arXiv；自己画示意图。本仓库不复制论文原图。

---

## H. 还有问题？

开 issue，附：
- 环境（OS/GPU/驱动/Python/torch/mujoco/mjlab commit）；
- 完整命令；
- 完整报错；
- 数据/ckpt 版本；
- 已尝试的修复。

模板见 `.github/ISSUE_TEMPLATE/bug_report.yml`。
