# 11 · 视频制作与 B 站上传

> **目标**：把「多组合动作测试」做成一条 1 分钟左右的演示视频，既能在 GitHub README/Pages 自动播放，也能直接投 B 站。
> 本文给：分镜脚本、渲染/编码命令、GitHub 展示方式、B 站上传步骤与元数据模板。

---

## 1. 视频定位

| 项 | 选择 |
|---|---|
| 时长 | 50–70 秒（GitHub 注意力）；B 站可 1–3 分钟 |
| 内容 | 4 段动作：走+90°转身 → 慢跑 → 跳舞 → 跳跃；每段标题卡 |
| 画面 | 实心 G1 = 策略；蓝色半透明 = 参考；底部根误差 |
| 旁白 | 可选；无旁白时用字幕卡/底部文字 |
| 音乐 | 可选；B 站注意版权，用平台曲库/无版权音乐 |
| 分辨率 | GitHub 960×540；B 站 1920×1080 |
| 帧率 | 25/30fps；B 站 30/60fps |
| 编码 | H.264 / yuv420p / AAC（如有音轨） |

**本次成片**：`videos/combined_actions.mp4`，960×540，25fps，约 58s，H.264；`videos/combined_actions.json` 记录每段误差；`docs/assets/combined_actions.gif` 为 8s 预览。

---

## 2. 分镜脚本（58s）

| 时间 | 画面 | 文字 | 备注 |
|---|---|---|---|
| 0–3s | 标题卡：项目名 + 一句话 | `SuperMimic Reproduction · G1 whole-body tracking` | 黑底/蓝条 |
| 3–33s | Walk + 90° turn（30s） | `01 Walk + 90° turn` | 相机跟随；ghost 蓝色 |
| 33–37s | Jog（3.6s） | `02 Jog` | 选跟踪最好的前 180 帧 |
| 37–41s | Dance（4.4s） | `03 Dance` | 选前 220 帧，避免后段漂移 |
| 41–57s | Jump（16s） | `04 Jump` | 相机拉远到 2.8 |
| 57–60s | 尾卡：结果/仓库/二维码 | `0.874 normalized return · 2000 clips · 12GB GPU` | 可选 |

> 分镜的核心：**3 秒内出现机器人**；每段不超过 30 秒；标题卡不超过 1 秒；底部始终有「实心=策略，蓝色=参考」。

---

## 3. 渲染与编码

### 3.1 重新渲染

```bash
# GitHub 版（960×540）
MUJOCO_GL=egl uv run --group render python scripts/render_rollout.py \
  --ckpt weights/policy_getup_260k.pt \
  --npz data/npz/bones_seed_g1/combined_demo.npz \
  --segments docs/assets/combined_demo_segments.json \
  --out videos/combined_actions.mp4

# B 站 1080p（更慢；CPU 渲染约 30–60 分钟）
MUJOCO_GL=egl uv run --group render python scripts/render_rollout.py \
  --ckpt weights/policy_getup_260k.pt \
  --npz data/npz/bones_seed_g1/combined_demo.npz \
  --segments docs/assets/combined_demo_segments.json \
  --width 1920 --height 1080 --fps 30 \
  --out videos/combined_actions_1080p.mp4
```

### 3.2 压缩 / 转码

```bash
FFMPEG=$(uv run python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")

# Web 版：CRF 26，faststart
"$FFMPEG" -y -i videos/combined_actions.mp4 -c:v libx264 -crf 26 -preset slow \
  -pix_fmt yuv420p -movflags +faststart videos/combined_actions_web.mp4

# B 站 1080p：从 960×540 放大（不推荐，最好重渲染 1080p）
"$FFMPEG" -y -i videos/combined_actions.mp4 \
  -vf "scale=1920:1080:flags=lanczos,fps=30" \
  -c:v libx264 -b:v 10M -maxrate 12M -bufsize 24M -preset slow \
  -pix_fmt yuv420p -movflags +faststart videos/combined_actions_1080p.mp4
```

### 3.3 加音轨（可选）

```bash
"$FFMPEG" -y -i videos/combined_actions_1080p.mp4 -i bgm.mp3 \
  -shortest -c:v copy -c:a aac -b:a 192k videos/combined_actions_bilibili.mp4
```

> B 站版权：不要用未授权流行音乐；用 B 站曲库/CC0/自己生成。

### 3.4 封面

- 尺寸 16:9，建议 1920×1080 或 1146×717；
- 本仓库已生成 `docs/assets/bilibili_cover.png`（1920×1080）和 `docs/assets/social_preview.png`（1280×640）；
- 画面：机器人 + 大字标题 + 4 个技能；
- 工具：PIL/Canva/Figma；不要用论文原图。

---

## 4. GitHub 上怎么显示

### 4.1 README

GitHub 的 Markdown **不会自动播放 MP4**。两种做法：

1. **GIF（推荐）**：`![...](docs/assets/combined_actions.gif)`，自动循环；
2. **MP4 链接**：`[▶ 观看完整视频](videos/combined_actions.mp4)`，点击下载/播放。

本仓库 README 用 GIF 做 hero，视频放 `videos/` 并在文档里链接。

**GIF 生成**见 [08-visualization](08-visualization.md) §3.1。目标 ≤8MB；如果超了，降分辨率/帧率/时长。

### 4.2 GitHub Pages

`docs/index.md` 用 HTML5 `<video>`：

```html
<video controls autoplay muted loop playsinline width="960" poster="assets/combined_actions_poster.png">
  <source src="assets/combined_actions.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video>
```

注意：
- Pages 从 `docs/` 部署，视频必须在 `docs/assets/`；
- `autoplay` 需要 `muted`；
- 加 `poster` 首帧，避免黑屏；
- 视频不要超过 50MB，否则移动端加载慢。

### 4.3 GitHub Release

- `<100MB` 可直接作为 Release asset；
- 视频/GIF 也可放 Release，README 链接过去；
- 大文件（>100MB）用 Git LFS 或外链。

---

## 5. B 站上传步骤

### 5.1 准备

- B 站账号 + 实名认证（投稿需要）；
- 视频文件：MP4/H.264，1080p，30/60fps，8–12Mbps；
- 封面：16:9，清晰大字；
- 标题/简介/标签/分区（见 §5.3）；
- 可选字幕（.srt）；B 站支持自动字幕/手动上传。

### 5.2 上传流程

1. 打开 [B 站创作中心](https://member.bilibili.com/) → **投稿** → **视频投稿**；
2. 上传 `combined_actions_bilibili.mp4`；
3. 填写：
   - **分区**：科技 → 计算机技术 / 人工智能（按当时分区为准）；
   - **标题**：见 §5.3；
   - **简介**：项目一句话 + 结果 + GitHub 链接 + 文档链接 + 数据/权重说明；
   - **标签**：`人形机器人`、`Unitree G1`、`强化学习`、`MuJoCo`、`动作跟踪`、`世界模型`、`Sim2Real`、`具身智能`；
   - **封面**：上传 16:9 图；
   - **字幕**：可选；
   - **AI 内容声明**：如平台要求，勾选「AI 生成内容」/注明；
4. 选择**自制**/转载（本视频为自制）；
5. 定时发布/立即发布；
6. 审核通过后，复制 `BV` 号。

### 5.3 元数据模板

**标题（≤80 字符，选一个）**：

```text
SuperMimic 复现：一张 12GB 显卡训练 G1 人形全身动作跟踪
一个策略学会走跑跳跳：SuperMimic + Unitree G1 仿真复现
G1 人形机器人多组合动作跟踪：走→跑→舞→跳（MuJoCo 仿真）
```

**简介**：

```text
对 SuperMimic（arXiv:2610.28480，CoRL 2026）的独立复现：
可微世界模型 + 短视野 BPTT，让 Unitree G1 跟踪大规模动作库。

本视频展示 walk → jog → dance → jump 四段组合动作。
实心机器人 = 策略；蓝色半透明 = 参考动作。
视频由 CPU MuJoCo 无 GPU 渲染，权重与脚本均开源。

结果：12GB 单卡 / 256 环境 / 24h，2000 条 BONES-SEED 子集归一化回报 0.874；
世界模型 8 步误差 0.004–0.005。

代码/文档：https://github.com/YOUR_GITHUB_USER/supermimic-repro
论文：https://arxiv.org/abs/2610.28480

#人形机器人 #UnitreeG1 #强化学习 #MuJoCo #具身智能
```

**标签**（B 站最多 10 个）：

```text
人形机器人, Unitree G1, 强化学习, MuJoCo, 动作跟踪,
世界模型, 具身智能, Sim2Real, 机器人仿真, SuperMimic
```

**置顶评论**：

```text
代码/权重/文档都在 GitHub：https://github.com/YOUR_GITHUB_USER/supermimic-repro
视频对应的 checkpoint：weights/policy_getup_260k.pt（35.6MB）
渲染脚本：scripts/render_rollout.py（CPU 即可，无需 GPU）
```

### 5.4 审核与发布后

- 审核通常几分钟到几小时；被退回常见原因：封面/标题夸大、音乐版权、二维码/引流；
- 发布后把 `BV` 号填到 README 的「Video」链接：

```markdown
[![Bilibili](https://img.shields.io/badge/Bilibili-观看-blue)](https://www.bilibili.com/video/BVxxxx)
```

- 在 GitHub Pages 嵌入：

```html
<iframe src="//player.bilibili.com/player.html?bvid=BVxxxx&page=1&autoplay=0"
        scrolling="no" border="0" frameborder="no" framespacing="0"
        allowfullscreen="true" width="960" height="540"></iframe>
```

### 5.5 B 站合规提醒

- 不使用未授权音乐/字体/影像；
- 不夸大「真机零样本」；本视频是仿真；
- 如平台要求，标注 AI 生成/合成内容；
- 数据/权重许可写清楚（BONES-SEED 研究用途）。

---

## 6. 发布检查清单

- [ ] 视频 ≤70s，3 秒内出现机器人
- [ ] 实心/蓝色图例清楚
- [ ] 标题卡/尾卡无错别字
- [ ] 每段有名称和误差（可选）
- [ ] MP4 能在 Chrome/Safari/手机播放（H.264/yuv420p）
- [ ] GIF ≤8MB，自动循环
- [ ] 封面 16:9，文字可读
- [ ] README/Pages 链接可点
- [ ] B 站简介含 GitHub/文档/许可
- [ ] 权重/脚本/视频版本一致（`.json` 报告）
