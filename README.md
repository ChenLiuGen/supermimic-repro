# SuperMimic Reproduction — G1 Whole-Body Tracking with a Differentiable World Model

Independent, from-scratch reproduction of **SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model** ([arXiv:2610.28480](https://arxiv.org/abs/2610.28480), CoRL 2026), built on [mjlab](https://github.com/mujocolab/mjlab) and MuJoCo Warp. The policy tracks arbitrary Unitree G1 reference motions from a large motion library; the world model is a learned, differentiable dynamics MLP and the policy is trained by short-horizon BPTT inside it.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![MuJoCo Warp](https://img.shields.io/badge/sim-MuJoCo%20Warp-2f6f4e.svg)](https://github.com/google-deepmind/mujoco_warp)
[![Paper](https://img.shields.io/badge/paper-arXiv%3A2610.28480-b31b1b.svg)](https://arxiv.org/abs/2610.28480)

![Combined actions: walk, jog, dance and jump tracked by the G1 policy](docs/assets/combined_actions.gif)

*One policy, four motion skills. Solid robot = policy roll-out, translucent blue = reference. Rendered headlessly on CPU MuJoCo; see [docs/08-visualization.md](docs/08-visualization.md).*

---

## What is in this repository

| Layer | Contents |
|---|---|
| **Algorithm** | Differentiable 71-D state world model, imagination roll-outs (H=32), BPTT policy update, GAE critic, return-based reset sampling, analytic reward/termination/observation heads |
| **Environment** | mjlab `ManagerBasedRlEnv` for G1: multi-clip motion command, 10-frame proprio history, 10-frame future goal, domain randomisation, `clip_end` time-outs, optional get-up training (immune episodes, pushes, lying resets) |
| **Data pipeline** | CSV/BVH → 50 Hz `motion.npz`, BONES-SEED filtering, compact fp16 motion library (~7 GB for 142k clips), combined-action builder |
| **Training** | Single-GPU and `torchrun` data-parallel loops, `torch.compile` imagination, checkpoint/resume, Appendix-F benchmark, push and get-up evaluations |
| **Visualisation** | Interactive `play.py` (native MuJoCo / viser) and a **GPU-free** `render_rollout.py` that produces MP4s with the reference ghost |
| **Weights** | Two policy-only checkpoints (35.6 MB each): a 236k-iteration tracker and a 260k get-up-capable tracker |
| **Docs** | Paper walkthrough, environment, data, training, evaluation, visualisation, deployment, open-source playbook, FAQ, full reproduction plan / experiment log |

The reproduction is deliberately **not** a line-by-line copy of the official code: it re-implements the world model, imagination trainer, multi-clip library, return-based sampler, full state I/O, benchmark and get-up extensions on top of mjlab.

---

## Results at a glance

Evaluation follows the paper's Appendix F: every clip is played from its first frame, deterministic policy, no observation/action noise, no domain randomisation. Normalised return is `Σ reward / (0.1 × steps)`; 1.0 is perfect tracking. "Fail" means the pelvis height/tilt termination fired before the clip ended.

| Run | Data | Hardware | Observation | Training | Norm. return | Failures |
|---|---|---|---|---|---|---|
| Paper Fig. 4a | LAFAN1, 40 clips | 1×H100 | paper | 1.2 h | 0.82 | — |
| `e2` | LAFAN1, 40 clips | 1×32 GB | paper | 1.8 h | 0.56 | 9/40 |
| `e3` | LAFAN1, 40 clips | 1×32 GB | + anchor-relative | 1.66 h | 0.824 | 5/40 |
| `e3` long | LAFAN1, 40 clips | 1×32 GB | + anchor-relative | 3.3 h | **0.904** | 3/40 |
| `e5` | BONES-SEED, 129.9k | 1×32 GB | + anchor-relative | 4.2 h | **0.934** (2k subset) | 6/2,000 |
| **this work, 12 h** | BONES-SEED, 142.2k | **1×12 GB** | paper | 12 h | 0.808 (2k subset) | 111/2,000 |
| **this work, 24 h** | BONES-SEED, 142.2k | **1×12 GB** | paper | 12 h + 12 h resume | **0.874** (2k subset) | 76/2,000 |
| Paper Table A.8 | BONES-SEED, 129.5k | 1×H100 | paper | 3 h | >0.90 | 25/129,514 |

The 12 GB run is the main result of this repository: it reaches **0.874** on a fixed 2,000-clip BONES-SEED subset, closing most of the gap to the paper's 0.90 while using 1/16 of the environment batch (256 vs 4,096). World-model 8-step error is **0.0040–0.0048**, better than the paper's 0.007–0.011; the remaining gap is actor experience, not model accuracy. See [docs/07-evaluation.md](docs/07-evaluation.md) for the full breakdown and caveats.

> **Read the caveats first if you want to compare numbers.** The 32 GB runs use BeyondMimic-style anchor-relative observations and are *not* the paper observation protocol; `e2` is the paper protocol and tops out at 0.56 on LAFAN1. The 12 GB run uses the paper protocol but unfiltered BONES-SEED (142,220 vs 129,514 clips). These deviations are documented instead of hidden.

---

## Quickstart

### 1. Environment

```bash
git clone https://github.com/YOUR_GITHUB_USER/supermimic-repro.git
cd supermimic-repro

# Python 3.12 + locked CUDA build
uv sync
# optional, for MP4/GIF rendering without a GPU
uv sync --group render
```

Requirements: Linux, Python 3.12, an NVIDIA GPU for training (MuJoCo Warp). Playback and the headless renderer work on CPU.

If `mujoco` cannot find its shared library in a relocated virtualenv:

```bash
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/mujoco${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

### 2. Get a policy and a reference clip

Two policy-only checkpoints are included:

| Checkpoint | Iteration | What it is |
|---|---|---|
| [`weights/policy_getup_260k.pt`](weights/policy_getup_260k.pt) | 260k | tracker fine-tuned for fall recovery; used in the demo video |
| [`weights/policy_tracker_236k.pt`](weights/policy_tracker_236k.pt) | 236k | 24 h low-VRAM tracking baseline (0.874 on the 2k subset) |

The full training state (world model, critic, optimizers, sampler) is not in git; see [weights/README.md](weights/README.md) for the Hugging Face links.

Reference motions are not distributed here. Use LAFAN1 (40 clips, ~2.45 h) for a quick start, or BONES-SEED for the full pipeline:

```bash
# LAFAN1 retargeted to G1, 50 Hz
mkdir -p data/npz/lafan1
# download lvhaidong/LAFAN1_Retargeting_Dataset (g1 split) and convert:
uv run python scripts/data/csv_to_npz_batch.py --help
```

### 3. Watch a policy

```bash
# native MuJoCo window (needs a display)
uv run python scripts/play.py --ckpt weights/policy_getup_260k.pt \
  --npz-dir data/npz/lafan1 --clips walk1_subject1

# browser viewer (viser) on a headless machine
uv run python scripts/play.py --ckpt weights/policy_getup_260k.pt \
  --npz-dir data/npz/lafan1 --clips walk1_subject1 --viewer viser
```

### 4. Render the demo video without a GPU

```bash
export MUJOCO_GL=egl          # or osmesa if EGL is unavailable
uv run --group render python scripts/render_rollout.py \
  --ckpt weights/policy_getup_260k.pt \
  --npz data/npz/bones_seed_g1/combined_demo.npz \
  --segments docs/assets/combined_demo_segments.json \
  --out videos/combined_actions.mp4
```

This rebuilds the mjlab G1 model, runs the policy at 50 Hz on CPU MuJoCo, draws the reference as a translucent blue skeleton and encodes an MP4 with `imageio-ffmpeg`. See [docs/08-visualization.md](docs/08-visualization.md).

### 5. Train

```bash
# small, fast smoke test (LAFAN1)
uv run sm-train --run-name smoke --data.npz-dir data/npz/lafan1 \
  --env.num-envs 256 --policy-trainer.batch-size 256 --schedule.max-hours 1

# full BONES-SEED run on a 12 GB GPU (as reported above)
uv run sm-train --run-name bones_seed_12h \
  --data.library data/library/bones_seed_compact.pt \
  --env.num-envs 256 --policy-trainer.batch-size 256 --schedule.max-hours 12
```

Training commands, resume, get-up fine-tuning and multi-GPU are covered in [docs/06-training.md](docs/06-training.md).

---

## Repository map

```
src/supermimic/
  config.py              TrainConfig (tyro CLI)
  data/                  CSV/BVH → npz, replay buffer, recorder
  envs/                  mjlab env cfg, multi-clip command, observations, rewards, terminations
  kinematics/            differentiable G1 position + velocity FK
  world_model/           71-D dynamics MLP, termination/reward/observation heads, trainer
  imagination/           H-step roll-out, Eq. 2 objective, GAE critic, BPTT policy trainer
  policy/                motion encoder + shared decoder (+ critic)
  training/              Algorithm A.1 loop, cosine LR, data parallel
  eval/                  Appendix-F benchmark
scripts/
  data/                  csv_to_npz_batch.py, filter_bones_seed.py, build_library.py
  train.py / play.py     training entry and interactive replay
  eval_benchmark.py      full-clip benchmark
  render_rollout.py      headless CPU-MuJoCo video renderer
  export_policy.py       strip a full checkpoint to a 35.6 MB policy file
  make_combined_demo.py  concatenate clips into one reference (optional yaw alignment)
tests/                   FK / analytic head / env / world model / imagination / data tests
docs/                    see the table below
weights/                 policy-only checkpoints and model card
videos/                  rendered demos (MP4/GIF)
```

---

## Documentation

| Document | What it answers |
|---|---|
| [docs/01-overview.md](docs/01-overview.md) | What is reproduced, what is different, and how to read the repo |
| [docs/02-paper-notes.md](docs/02-paper-notes.md) | SuperMimic paper walkthrough: motivation → architecture → losses → data → information flow → worked example |
| [docs/03-workflow.md](docs/03-workflow.md) | The embodied-simulation development workflow: phases, gates, tests L0–L5, agent loop and checkpoint protocol |
| [docs/04-environment.md](docs/04-environment.md) | Exact environment build (uv, CUDA, MuJoCo Warp, headless EGL), troubleshooting |
| [docs/05-data-pipeline.md](docs/05-data-pipeline.md) | BONES-SEED/LAFAN1 download, clip vs motion, retargeting, 50 Hz conversion, compact library, combined actions |
| [docs/06-training.md](docs/06-training.md) | Training algorithm, configuration, 12 GB tuning, resume, get-up, multi-GPU |
| [docs/07-evaluation.md](docs/07-evaluation.md) | Appendix-F protocol, reproduction table, per-term metrics, failure analysis |
| [docs/08-visualization.md](docs/08-visualization.md) | `play.py`, viser, headless CPU renderer, video/GIF production |
| [docs/09-deployment.md](docs/09-deployment.md) | ONNX export, VLA integration, real-robot path, safety and limitations |
| [docs/10-open-source-playbook.md](docs/10-open-source-playbook.md) | GitHub release workflow, templates, repository settings, content tuning |
| [docs/11-video-and-bilibili.md](docs/11-video-and-bilibili.md) | Video specs and Bilibili upload steps |
| [docs/12-development-log.md](docs/12-development-log.md) | Sanitised milestone log, decisions and lessons |
| [docs/13-faq.md](docs/13-faq.md) | Common failures and fixes |
| [docs/appendix/](docs/appendix/) | Paper spec (U1–U20), full reproduction plan, experiment log, review log |

---

## Scope and limitations

- **Simulation only.** Real-robot deployment is a design and ONNX export path, not a validated hardware result. See [docs/09-deployment.md](docs/09-deployment.md).
- **One GPU, one policy.** The code supports `torchrun` data parallelism, but the reported low-VRAM result is single-GPU. No PPO-Sim / PPO-WM baselines, no velocity interface, no H×critic ablation.
- **Hard splices.** `make_combined_demo.py` supports optional yaw alignment and blending; the default demo concatenates clips with xy alignment only, so a per-segment reset is used for the video. Continuous 2-minute tracking drifts at the walk→jog boundary — an honest limitation of the current reference builder.
- **Dataset licence.** BONES-SEED is not redistributed. The model weights are trained on it; check its terms before commercial use. Code is MIT.
- **Version drift.** The reproduction pins mjlab to commit `8bb2bc9` and MuJoCo/MuJoCo Warp 3.16. The official SuperMimic repository has since moved to the MuJoCo 4.x line; do not mix the two stacks.

---

## Citation

If this repository helps your work, please cite the paper and this reproduction:

```bibtex
@inproceedings{liao2026supermimic,
  title   = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author  = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  booktitle = {Conference on Robot Learning (CoRL)},
  year    = {2026},
  eprint  = {2610.28480},
  archivePrefix = {arXiv}
}

@software{supermimic_repro2026,
  title  = {SuperMimic Reproduction: G1 Whole-Body Tracking with a Differentiable World Model},
  author = {SuperMimic Reproduction Contributors},
  year   = {2026},
  url    = {https://github.com/YOUR_GITHUB_USER/supermimic-repro}
}
```

## Licence and acknowledgements

Code is released under the [MIT License](LICENSE). Model weights are a derivative of BONES-SEED training data and are provided for research use; see [weights/README.md](weights/README.md) and [NOTICE](NOTICE). The Unitree G1 MJCF and actuator parameters come from [mjlab](https://github.com/mujocolab/mjlab) (Apache-2.0); MuJoCo / MuJoCo Warp are Apache-2.0. The paper, figures and BONES-SEED remain the property of their respective authors.

Thanks to the SuperMimic authors for releasing the paper and the official code, and to the mjlab maintainers for the simulation stack.
