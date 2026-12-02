# 08 · 可视化：从交互回放到无 GPU 视频

> **一句话**：`play.py` 用 GPU 仿真 + 原生/viser 查看器做交互调试；`render_rollout.py` 用 CPU MuJoCo 重建同一模型与策略，离屏渲染带参考 ghost 的 MP4。前者用来找问题，后者用来产出可复现的视频。

---

## 1. 两种查看器

`scripts/play.py` 支持：

| 查看器 | 触发 | 适用 |
|---|---|---|
| 原生 MuJoCo 窗口 | `--viewer native`（有 `DISPLAY`/`WAYLAND_DISPLAY`） | 本地调试，键盘控制 |
| viser 浏览器 | `--viewer viser` 或自动检测无显示 | 远程/容器；浏览器 3D |

```bash
# 有显示器
uv run python scripts/play.py --ckpt weights/policy_getup_260k.pt \
  --npz-dir data/npz/lafan1 --clips walk1_subject1 --viewer native

# 无显示器：浏览器打开 http://localhost:8080
uv run python scripts/play.py --ckpt weights/policy_getup_260k.pt \
  --npz-dir data/npz/lafan1 --clips walk1_subject1 --viewer viser
```

关键参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ckpt` | 必填 | policy-only 或全量 ckpt（`load_policy_from_checkpoint` 只读 policy） |
| `--npz-dir` | `data/npz/lafan1` | 参考动作目录 |
| `--clips` | None | 只加载指定 clip 名 |
| `--num-envs` | 1 | 并行 env 数；多 env 时 viewer 选一个显示 |
| `--viewer` | `auto` | `auto/native/viser` |
| `--ghost` | True | 画参考 ghost |
| `--sampling` | `start` | `start` 从首帧；`uniform` 随机帧 |
| `--no-terminations` | False | 关闭根高/倾角终止（看起身时用） |

**键盘（原生窗口）**：空格暂停、右箭头单步、`+/-` 调速、退格重置。

**ghost 的含义**：
- 实心机器人 = 策略执行；
- 浅蓝半透明 = 参考动作；
- 重合 = 跟踪好；飘走 = 漂移/失败。

> `play.py` 的 ghost 是 mjlab viewer 的 debug 可视化，不是世界模型预测。世界模型精度的直观检查在训练日志的 `wm/online_nse_8step`；官方 `play.py` 的「幽灵」是另一套实现，本仓库不混用。

---

## 2. 无 GPU 渲染：`render_rollout.py`

### 2.1 为什么需要

- 服务器/CI 没有显示器，也可能没有 GPU；
- 录屏 viser 不稳定、分辨率不可控；
- 论文/README 需要可复现的 MP4/GIF，且要与 ckpt 绑定。

`render_rollout.py` 做四件事：
1. 用 mjlab 的 G1 资产 + 相同执行器/PD/求解器设置，编译一个 CPU MuJoCo 模型；
2. 从 `motion.npz` 的首帧重置（与 Appendix-F 一致）；
3. 以 50Hz 跑策略，4×5ms 子步；
4. 用 EGL/OSMesa 离屏渲染，PIL 叠字，imageio-ffmpeg 编码。

### 2.2 安装

```bash
uv sync --group render
export MUJOCO_GL=egl        # 无 EGL 时用 osmesa
```

### 2.3 快速冒烟

```bash
uv run --group render python scripts/render_rollout.py \
  --ckpt weights/policy_getup_260k.pt \
  --npz data/npz/bones_seed_g1/combined_demo.npz \
  --start 0 --steps 150 --no-titles \
  --out videos/_smoke.mp4
```

期望：约 3 秒、960×540、能播放；同目录生成 `_smoke.json`（每段根误差）。

### 2.4 生成组合动作视频

```bash
MUJOCO_GL=egl uv run --group render python scripts/render_rollout.py \
  --ckpt weights/policy_getup_260k.pt \
  --npz data/npz/bones_seed_g1/combined_demo.npz \
  --segments docs/assets/combined_demo_segments.json \
  --out videos/combined_actions.mp4
```

`combined_demo_segments.json`：

```json
[
  {"name":"Walk + 90 deg turn","start":0,"steps":1500,"distance":2.3},
  {"name":"Jog","start":3373,"steps":180,"distance":2.5},
  {"name":"Dance","start":3731,"steps":220,"distance":2.5},
  {"name":"Jump","start":4193,"steps":800,"distance":2.8}
]
```

产物：`videos/combined_actions.mp4` + `.json`（含每段 `mean_root_error_m` / `final_root_error_m` / 渲染帧数）。
**当前视频**：4 段 + 标题卡，约 58 秒，25fps，960×540；平均根误差 0.035–0.105m。

### 2.5 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ckpt` | `weights/policy_getup_260k.pt` | policy-only |
| `--npz` | `data/npz/bones_seed_g1/combined_demo.npz` | 参考动作 |
| `--out` | `videos/combined_actions.mp4` | 输出 |
| `--segments` | 内置 4 段 | JSON（`name/start/steps/distance/description`） |
| `--width/--height` | 960/540 | 输出分辨率；支持 1920×1080 |
| `--fps` | 25 | 50Hz 控制按 `round(50/fps)` 抽帧 |
| `--start/--steps` | None | 单段快速验证 |
| `--no-ghost` | False | 不画参考 skeleton |
| `--no-titles` | False | 不插标题卡 |
| `--device` | cpu | 策略设备；渲染始终 CPU |

### 2.6 实现细节（改脚本时看）

- **模型**：`Entity(get_g1_robot_cfg()).compile()`，加地板/网格/灯光；`opt.timestep=0.005`、`implicitfast`、`iterations=10`、`ls_iterations=20`、`cone=pyramidal`。
- **动作映射**：策略输出按**关节顺序**（29），不是执行器顺序；`_joint_mapping` 把 joint → actuator id 映射好。这是最容易错的一处。
- **观测**：`joint_pos - default`、`joint_vel`、`base_ang_vel`（qvel[3:6]）、`projected_gravity`；10 帧历史，term-major，动作历史 reset 时为零。
- **目标**：直接用训练同款 `goal_features`，未来 10 帧 × 68。
- **ghost**：参考 `body_pos_w` 的父子胶囊；跳过零长度段（`pelvis→waist`、`waist_roll→torso` 在数据里重合，零长度胶囊会让渲染器崩）。
- **渲染顺序**：先创建 `Renderer`，再加载策略/`torch`；反过来在某些 EGL 环境会段错误。
- **透明**：ghost `transparent=True`，`rgba` alpha 0.42；参考与策略重合时只看到蓝色边缘。

---

## 3. 视频规格（GitHub / B 站）

| 用途 | 规格 | 备注 |
|---|---|---|
| GitHub README GIF | 480×270, 10–12fps, ≤8MB | 自动播放；放 `docs/assets/combined_actions.gif` |
| GitHub Pages / 仓库 MP4 | 960×540, 25fps, H.264, ≤50MB | `<video controls>` 可直接播 |
| B 站 | 1920×1080, 30/60fps, H.264, 8–12Mbps | 从 960×540 放大或重渲染 1080p |
| 论文/幻灯片 | 1920×1080, 30fps | 可加标题卡/指标叠字 |

**本次视频**：960×540 / 25fps / H.264 / yuv420p / 约 58s。GIF 只取前 8 秒。

### 3.1 生成 GIF

```bash
uv run --group render python - <<'PY'
import imageio.v2 as iio
from PIL import Image
r = iio.get_reader("videos/combined_actions.mp4")
frames = []
for i, frame in enumerate(r):
    if i >= 8 * 25:  # 8 s
        break
    if i % 2 == 0:   # 12.5 fps
        im = Image.fromarray(frame).resize((480, 270), Image.LANCZOS)
        frames.append(im)
frames[0].save("docs/assets/combined_actions.gif", save_all=True,
               append_images=frames[1:], duration=80, loop=0, optimize=True)
print(len(frames), "frames")
PY
```

如果 GIF >8MB：降到 400×225、10fps、`colors=128`，或只取 5 秒。

### 3.2 压缩 MP4

```bash
FFMPEG=$(uv run python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
"$FFMPEG" -y -i videos/combined_actions.mp4 -c:v libx264 -crf 26 -preset slow \
  -pix_fmt yuv420p -movflags +faststart videos/combined_actions_web.mp4
```

---

## 4. 常见问题

| 现象 | 原因 | 修复 |
|---|---|---|
| `ValueError: Image width > framebuffer width` | 没设 offscreen 尺寸 | 脚本已设 `offwidth/offheight`；自写脚本要设 |
| 全黑/崩溃 | EGL 上下文 / 零长度 ghost | 用本脚本；`MUJOCO_GL=egl`；检查零长度胶囊 |
| 段错误在 `renderer.render()` | 先加载 torch 再创建 Renderer | 先 `Renderer` 后 `Rollout`（脚本已处理） |
| 机器人不动 | 动作映射用了执行器顺序 | 用 `_joint_mapping` 的 joint→actuator 映射 |
| 视频与 `play.py` 不一致 | 评估/训练设置的细微差异 | 两者都用 deterministic、无噪声、同 ckpt；CPU 物理与 Warp 有微小差异 |
| GIF 太大 | 帧数/分辨率过高 | 降分辨率/fps/时长 |
| 颜色发白/过曝 | 灯光太强/材质太亮 | 调 `headlight.ambient/diffuse`、灯光 diffuse |

---

## 5. 视频与权重绑定

每个视频的 `.json` 报告记录 `checkpoint`、`npz`、`fps`、每段误差。发布时把：
- `videos/combined_actions.mp4`
- `videos/combined_actions.json`
- `docs/assets/combined_actions.gif`
- `weights/policy_getup_260k.pt`

放在一起，README 注明「视频由该 ckpt + 该脚本生成」，避免「视频和权重对不上」。
