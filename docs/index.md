---
title: SuperMimic Reproduction
description: G1 whole-body tracking with a differentiable world model
---

# SuperMimic Reproduction

**One differentiable world model + short-horizon BPTT for Unitree G1 whole-body motion tracking.**
Independent reproduction of [SuperMimic (arXiv:2610.28480)](https://arxiv.org/abs/2610.28480) on [mjlab](https://github.com/mujocolab/mjlab) / MuJoCo Warp.

<video controls autoplay muted loop playsinline width="960" poster="assets/combined_actions_poster.png">
  <source src="assets/combined_actions.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video>

*Walk → jog → dance → jump. Solid robot = policy; translucent blue = reference. Rendered on CPU MuJoCo; see [08-visualization](08-visualization.md).*

---

## Results

| Run | Data | Hardware | Observation | Training | Norm. return | Failures |
|---|---|---|---|---|---|---|
| Paper Fig. 4a | LAFAN1 40 | 1×H100 | paper | 1.2 h | 0.82 | — |
| `e2` | LAFAN1 40 | 1×32GB | paper | 1.8 h | 0.56 | 9/40 |
| `e3` | LAFAN1 40 | 1×32GB | +anchor | 1.66 h | 0.824 | 5/40 |
| `e5` | BONES 129.9k | 1×32GB | +anchor | 4.2 h | 0.934 (2k) | 6/2,000 |
| **this work 12h** | BONES 142.2k | **1×12GB** | paper | 12 h | 0.808 (2k) | 111/2,000 |
| **this work 24h** | BONES 142.2k | **1×12GB** | paper | 24 h | **0.874** (2k) | 76/2,000 |
| Paper Table A.8 | BONES 129.5k | 1×H100 | paper | 3 h | >0.90 | 25/129,514 |

> The 12 GB result uses 256 environments (paper: 4,096) and unfiltered BONES-SEED (142,220 vs 129,514 clips). The 32 GB `e3/e5` runs use anchor-relative observations and are not the same protocol. Read [07-evaluation](07-evaluation.md) before comparing numbers.

---

## Start here

- [Project overview](01-overview.md) — what is reproduced, what is different
- [Paper notes](02-paper-notes.md) — motivation → architecture → losses → data → worked example
- [Workflow](03-workflow.md) — phases, gates, L0–L5 tests, agent loop
- [Environment](04-environment.md) — uv, MuJoCo Warp, headless EGL
- [Data pipeline](05-data-pipeline.md) — BONES-SEED/LAFAN1, 50 Hz npz, compact library, combined actions
- [Training](06-training.md) — algorithm, 12 GB tuning, resume, get-up, multi-GPU
- [Evaluation](07-evaluation.md) — Appendix-F, results, failure analysis
- [Visualization](08-visualization.md) — play.py, viser, CPU renderer
- [Deployment](09-deployment.md) — ONNX, VLA, real robot, safety
- [Open-source playbook](10-open-source-playbook.md) — GitHub release, templates, content tuning
- [Video & Bilibili](11-video-and-bilibili.md) — specs and upload steps
- [Development log](12-development-log.md) — milestones, decisions, pitfalls
- [FAQ](13-faq.md) — common failures

---

## Quick start

```bash
git clone https://github.com/YOUR_GITHUB_USER/supermimic-repro.git
cd supermimic-repro
uv sync
uv sync --group render

# interactive (viser, browser on :8080)
uv run python scripts/play.py --ckpt weights/policy_getup_260k.pt \
  --npz-dir data/npz/lafan1 --clips walk1_subject1 --viewer viser

# headless video
MUJOCO_GL=egl uv run --group render python scripts/render_rollout.py \
  --ckpt weights/policy_getup_260k.pt \
  --npz data/npz/bones_seed_g1/combined_demo.npz \
  --segments docs/assets/combined_demo_segments.json \
  --out videos/combined_actions.mp4
```

---

## Citation

```bibtex
@inproceedings{liao2026supermimic,
  title={SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author={Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  booktitle={Conference on Robot Learning (CoRL)},
  year={2026},
  eprint={2610.28480},
  archivePrefix={arXiv}
}
```

Code: [MIT](https://github.com/YOUR_GITHUB_USER/supermimic-repro/blob/main/LICENSE) · weights: research use, see [weights/README.md](https://github.com/YOUR_GITHUB_USER/supermimic-repro/blob/main/weights/README.md).
