# 10 · 开源发布工作流：从本地工程到 GitHub 可维护仓库

> **适用**：一个已经能跑、但还带本地路径/实验残留/个人信息的机器人学习项目。
> **目标**：产出一个「陌生人能 clone、能复现、能提 issue、能看懂」的 GitHub 仓库，而不是把工作目录压缩上传。
> **本文分六步**：审计 → 重构 → 分支/提交 → GitHub 设置 → 内容调谐 → 发布后维护。每一步都给命令、模板和验收。

---

## 0. 发布前检查清单（先过一遍）

- [ ] 代码能在他机按 README 跑通（至少 CPU 单测 + 1 条 clip）
- [ ] 没有密码/token/私钥/内网 IP/个人 home 路径
- [ ] 没有 `data/`、`logs/`、`.venv/`、`wandb/` 等大文件
- [ ] 权重/视频有明确来源、许可、生成方式
- [ ] LICENSE / NOTICE / CITATION 齐全
- [ ] README 有：是什么、结果、快速开始、文档索引、局限
- [ ] 有 CI（至少 lint + 敏感信息扫描）
- [ ] 有 issue/PR 模板
- [ ] 有分支保护/发布 tag 计划

---

## 1. 审计：先找「不能发」的东西

### 1.1 敏感信息扫描

```bash
# 绝对路径（home/用户目录）
rg -n --hidden -g '!.git' -g '!*.lock' \
  '(/home/[^/ ]+|/Users/[^/ ]+|[A-Z]:\\\\Users\\\\)' .

# token/key/密码
rg -n --hidden -g '!.git' -g '!*.lock' \
  '(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|BEGIN (RSA|OPENSSH|PRIVATE) KEY|WANDB_API_KEY\s*=\s*[^ <]+|password\s*=\s*[^ <]+)' .

# 邮箱/内网 IP/用户名
rg -n --hidden -g '!.git' -g '!*.lock' \
  '([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\b(10|172\.(1[6-9]|2[0-9]|3[01])|192\.168)\.[0-9]{1,3}\.[0-9]{1,3}\b)' .

# 大文件（>50MB）
find . -path ./.git -prune -o -type f -size +50M -print
```

本仓库附带一个可复用的扫描器：

```bash
python scripts/check_sensitive.py --root .
```

它会在 CI 里跑；命中即失败。规则与 allowlist 见脚本头部注释。

### 1.2 清理实验残留

```bash
# 典型不该提交的
data/ logs/ results/ checkpoints/ wandb/ .venv/ __pycache__/ .pytest_cache/
*.npz *.pt（weights/ 除外） *.tar *.mp4（videos/ 除外）
```

`.gitignore` 按「可再生产物 / 缓存 / 密钥 / 编辑器」分组；**不要**忽略 `docs/`、`weights/`、`videos/`。

### 1.3 许可与第三方

| 资产 | 处理 |
|---|---|
| 自己的代码 | MIT / Apache-2.0；`LICENSE` |
| mjlab / MuJoCo / Warp | Apache-2.0；`NOTICE` 致谢，不复制其代码 |
| Unitree G1 MJCF/网格 | 来自 mjlab；遵循其许可；不要单独再分发模型资产 |
| BONES-SEED / LAFAN1 | 不随仓库分发；README 给下载入口与条款 |
| 论文 PDF/图 | 不复制；链接 arXiv；自己画示意图 |
| 训练权重 | 若在受限数据上训练，标注「研究用途」；不要声称 MIT 覆盖权重 |

---

## 2. 重构：让仓库「像项目」而不是「像工作目录」

### 2.1 推荐目录

```text
.
├── README.md                 # 英文主入口
├── README.zh-CN.md           # 中文入口
├── LICENSE
├── NOTICE
├── CITATION.cff
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── CHANGELOG.md
├── pyproject.toml
├── uv.lock
├── .gitignore
├── .gitattributes
├── .github/
│   ├── workflows/ci.yml
│   ├── workflows/pages.yml
│   ├── ISSUE_TEMPLATE/bug_report.yml
│   ├── ISSUE_TEMPLATE/feature_request.yml
│   └── PULL_REQUEST_TEMPLATE.md
├── src/<package>/
├── scripts/
├── tests/
├── docs/
│   ├── index.md              # GitHub Pages 首页
│   ├── 01-overview.md ... 13-faq.md
│   ├── assets/               # 图片/GIF/视频/JSON
│   └── appendix/
├── weights/
│   └── README.md
└── videos/
    └── README.md
```

### 2.2 文件命名

- 文档用 `NN-主题.md`，导航稳定；不要用中文文件名（跨平台/URL 编码麻烦），中文标题写在文件内。
- 脚本用动词：`train.py`、`render_rollout.py`、`export_policy.py`、`make_combined_demo.py`。
- 配置/数据/权重分目录，避免 `data/npz/...` 之外再套一层。

### 2.3 文档分层

| 层 | 读者 | 内容 |
|---|---|---|
| README | 路人/招聘/合作者 | 一句话、GIF、结果表、Quickstart、文档索引、局限 |
| docs/01–09 | 使用者 | 论文、环境、数据、训练、评测、可视化、部署 |
| docs/10–13 | 维护者 | 开源流程、视频、开发日志、FAQ |
| docs/appendix | 深度复现者 | 论文数值、完整计划、实验日志、评审 |

**规则**：README 不超过 ~250 行；细节全部下沉到 docs；每篇文档开头一句话结论。

---

## 3. 分支与提交：从本地到 GitHub

### 3.1 保留原仓库，另起干净分支

如果原仓库历史里有个人路径/邮箱/实验残留，推荐 **orphan 分支**（干净历史）：

```bash
# 在旧仓库里
git checkout --orphan opensource
git rm -rf --cached .
# 把整理好的文件放进来（不要带 data/logs/.venv）
git add .
git commit -m "feat: initial open-source release"
```

或者在新目录初始化，再 fetch 进旧仓库：

```bash
git init -b main supermimic-repro
cd supermimic-repro
git add .
git commit -m "feat: initial open-source release"
cd ../old-repo
git fetch ../supermimic-repro main:opensource
```

> 本文配套的本地仓库就是用「独立 staging repo → fetch 成分支」的方式，保留原 `master` 不动。
>
> ⚠️ **只推干净分支**：如果旧 `master` 历史里含 home 路径/个人邮箱/token，**不要** `git push --all`；只推 `opensource`（或把它改名成 `main`）和对应 tag。否则历史里的敏感信息仍然可见。

### 3.2 提交规范（Conventional Commits）

```text
<type>(<scope>): <subject>

[body: 为什么、影响范围、验证]
[footer: Refs #123]
```

| type | 用途 |
|---|---|
| `feat` | 新功能/新脚本 |
| `fix` | 修 bug/错误数字 |
| `docs` | 文档 |
| `test` | 测试 |
| `chore` | 构建/依赖/CI |
| `refactor` | 不改行为 |
| `perf` | 性能 |

**粒度**：一个可独立验收的步骤一个 commit；不要「攒一天再提交」。

### 3.3 分支策略

| 分支 | 用途 |
|---|---|
| `main` | 稳定、可发布 |
| `dev` | 集成（可选） |
| `feat/<topic>` | 新功能 |
| `fix/<topic>` | 修复 |
| `release/vX.Y.Z` | 发布准备（可选） |

保护 `main`：禁止 force push；PR 需 CI 通过 + 1 review；release 用 tag。

### 3.4 推送到 GitHub

```bash
# 新建空仓库（网页或 gh）
gh repo create YOUR_GITHUB_USER/supermimic-repro --public --source=. --remote=origin --push

# 或手动
git remote add origin https://github.com/YOUR_GITHUB_USER/supermimic-repro.git
git branch -M main
git push -u origin main                 # 只推干净分支
git push origin v0.1.0                  # 推 tag
# 不要 git push --all：旧历史可能含 home 路径/邮箱
```

**发布前替换占位符**：

```bash
rg -n 'YOUR_GITHUB_USER|YOUR_HF_USER' README.md README.zh-CN.md docs pyproject.toml CITATION.cff
# 逐个替换为真实账号；不要提交占位符
```

---

## 4. GitHub 仓库设置

### 4.1 基本信息

- **Description**：`Independent reproduction of SuperMimic: differentiable world model + BPTT for Unitree G1 whole-body tracking (mjlab / MuJoCo Warp).`
- **Topics**：`humanoid`, `motion-tracking`, `reinforcement-learning`, `world-model`, `mujoco`, `mjlab`, `unitree-g1`, `sim-to-real`, `robotics`
- **Website**：GitHub Pages 地址
- **Social preview**：用视频帧/架构图（1280×640）
- **Features**：Issues、Discussions（可选）、Projects（可选）、Wiki 关闭（文档在 docs/）

### 4.2 分支保护

- `main`：require PR、require status checks（CI）、require review、dismiss stale approvals、no force push、no deletion。
- 允许 squash merge；PR 标题用 Conventional Commits。

### 4.3 Releases / 权重

- 代码 tag：`v0.1.0`；Release notes 用模板。
- 权重 35.6MB 可直接放 `weights/`（<100MB GitHub 限制）；全量 ckpt（224MB）放 Hugging Face / Release asset（<2GB）。
- 大于 100MB 的文件用 Git LFS（`.gitattributes`）或外链；**不要**把 224MB 直接 `git add`。

```bash
git lfs install
git lfs track "weights/*.pt"
git add .gitattributes
```

### 4.4 GitHub Pages

`docs/index.md` 作为首页，`docs/assets/` 放视频/GIF；workflow 用 `actions/upload-pages-artifact` + `deploy-pages`。设置 Settings → Pages → Source: GitHub Actions。

---

## 5. CI 与模板

### 5.1 CI（本仓库 `.github/workflows/ci.yml`）

包含：
- `lint`：`ruff check` + `ruff format --check`（uvx，不装重依赖）
- `sanitize`：`python scripts/check_sensitive.py`
- `docs`：检查文档链接/占位符（可选）

> 训练/评测需要 GPU，不放在 GitHub-hosted runner；用 `workflow_dispatch` + self-hosted GPU 或本地脚本。

### 5.2 Issue 模板

- Bug report：环境、复现命令、期望/实际、日志、ckpt/数据版本。
- Feature request：动机、方案、影响范围、是否愿意 PR。
- Config：禁止空 issue，指向 docs/FAQ。

### 5.3 PR 模板

- 做了什么/为什么
- 如何验证（命令 + 结果）
- 影响范围（代码/数据/权重/文档）
- 检查清单（测试、文档、脱敏、许可）

### 5.4 Release notes 模板

```markdown
## Highlights
- ...

## Results
| run | data | hardware | return | failures |

## Breaking changes
- ...

## Assets
- policy_getup_260k.pt (35.6MB)
- combined_actions.mp4 / .gif

## Checksums
sha256: ...
```

---

## 6. 内容调谐：让 README 和文档「可读、可信、可传播」

### 6.1 README 的 10 个模块

1. 标题 + 一句话 + badges
2. Hero GIF/视频（3 秒内看懂）
3. What is here（能力表）
4. Results at a glance（表格 + 口径）
5. Quickstart（5 条命令内跑起来）
6. Repository map
7. Documentation index
8. Scope & limitations（主动说不能做什么）
9. Citation
10. License / Acknowledgements

### 6.2 写作规则

- **先结论后细节**：每节第一句是结论。
- **数字带口径**：数据/硬件/观测/训练时长/失败定义，缺一不可。
- **区分事实与推测**：论文数、实测数、估计数分开。
- **主动写局限**：比被 reviewer 问出来更可信。
- **中英双入口**：英文 README 面向国际，中文 README 面向本地；不要机翻堆砌。
- **图优于表，表优于段**：架构图/流程图/结果表。
- **可复制命令**：不要 `...` 省略关键参数；给默认值。

### 6.3 视觉

- Hero GIF：480×270，≤8MB，自动播放；内容选「走→跑→舞→跳」中最有动感的一段。
- 架构图：Mermaid（GitHub 原生渲染）或 SVG；不要截图。
- 结果图：用统一配色；坐标轴/单位/图例齐全。
- 视频：960×540 或 1080p；H.264；加标题卡/指标叠字；附 `.json` 报告。

### 6.4 SEO / 可发现性

- 标题含关键词：`SuperMimic`, `Unitree G1`, `humanoid`, `motion tracking`, `world model`。
- Topics 填满。
- README 第一段自然出现关键词，不堆砌。
- 文档标题用「问题式」：`How to ...`、`Why ...`。
- 相关项目互链：mjlab、BeyondMimic、SONIC、BONES-SEED。

### 6.5 可信度

- 给出「不能复现论文 0.90」的原因，而不是只挑最好数字。
- 给出失败案例（视频/表格）。
- 给出权重 hash/迭代数/训练配置。
- 给出 issue 模板，让用户能报「我按 README 跑失败」。

---

## 7. 发布流程（一次完整 release）

```text
1. 冻结代码：feature freeze，更新 CHANGELOG
2. 跑验收：L0/L1/L2 + 一次 200-clip 评测 + 渲染冒烟
3. 脱敏：check_sensitive.py + 人工看 README/文档/commit
4. 版本号：pyproject version / CITATION / tag
5. 构建产物：policy-only、视频、GIF、benchmark JSON
6. 写 release notes（模板见 §5.4）
7. 打 tag：git tag -a v0.1.0 -m "..."; git push origin v0.1.0（只推干净分支，不要 --all）
8. 创建 GitHub Release，上传权重/视频（大文件）
9. 开 GitHub Pages，检查视频/GIF
10. 发社区：X/知乎/B站/Reddit/r/robotics；附 1 张 GIF + 1 条命令
11. 监控 issue，48h 内回复
```

### 7.1 版本号

- `0.x`：API/配置可能变；
- `1.0`：训练/评测协议稳定，有外部复现；
- 每次 release 记录「与上个版本的结果差异」。

### 7.2 发布后维护

- 每月检查 issue/PR；
- 依赖升级用 dependabot，但 mjlab/MuJoCo 锁版本不要自动升；
- 新结果追加到 `docs/07-evaluation.md`，不要改旧数字；
- 破坏性变更写 migration note。

---

## 8. 本仓库的「内容调谐」案例

| 原始状态 | 调整 | 原因 |
|---|---|---|
| 根目录 14 篇 `docs/01-14` 编号文档，主题交叉 | 重组为 01–13 + appendix | 读者按目标找文档，而不是按时间 |
| 多个文档对 MuJoCo 版本说法冲突（3.16 vs 4.0.1） | 以 `uv.lock`/`pyproject` 为准，统一 3.16 | 代码是地面真相 |
| 机器 A/B、驱动、CPU、home 路径 | 改为「12GB/32GB GPU」；路径改相对 | 脱敏 + 可移植 |
| 结果表混用 0.56/0.82/0.90/0.934/0.874 | 分口径 + caveat + 主结果 | 避免误导 |
| README 只有中文摘要 | 英文主 README + 中文 README | 国际可读 + 本地可读 |
| 没有视频/GIF | CPU 渲染 + GIF + MP4 + JSON | 3 秒看懂 |
| 没有 CI/模板 | lint + sanitize + issue/PR 模板 | 可维护 |
| 权重 224MB 全量 ckpt | 导出 35.6MB policy-only；全量走 HF | GitHub 限制 |

---

## 9. 常用命令速查

```bash
# 检查大文件
find . -path ./.git -prune -o -type f -size +50M -print

# 检查占位符
rg -n 'YOUR_GITHUB_USER|YOUR_HF_USER|TODO|FIXME' README.md docs pyproject.toml

# 检查断链（需要 lychee）
lychee --offline docs README.md

# 生成依赖锁
uv lock

# 本地跑 CI 的 lint
uvx ruff check .
uvx ruff format --check .

# 敏感信息
python scripts/check_sensitive.py --root .

# 打 tag
git tag -a v0.1.0 -m "v0.1.0: first open-source release"
git push origin v0.1.0
```

---

## 10. 最后：开源不是「上传」，是「让别人能接手」

发布前问自己三个问题：

1. 一个陌生人按 README 能在 30 分钟内看到机器人动起来吗？
2. 一个 researcher 能按 docs 复现你的主结果吗？
3. 一个 maintainer 能在 6 个月后看懂为什么这样设计吗？

如果三个都是「能」，就可以发了。
