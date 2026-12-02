# Model weights

Two **policy-only** checkpoints are included. They contain `iteration`, the
policy state dict and the training config — enough for `scripts/play.py`,
`scripts/eval_benchmark.py` and `scripts/render_rollout.py`. They do **not**
contain the world model, critic, optimizers or replay sampler; those are only
needed for resuming training.

| File | Iteration | Size | SHA256 |
|---|---|---|---|
| `policy_getup_260k.pt` | 260,000 | 35.6 MB | `a12bac4f93cf653dbf755ead058b6a1837a2db6363aea4ff51e9c4bc817bfbf7` |
| `policy_tracker_236k.pt` | 236,350 | 35.6 MB | `ec7af10580149b8a239bf86e12383f536c9ddd77fb358b16321509d0e4a9afa3` |

## What each checkpoint is

### `policy_getup_260k.pt` — demo / fall recovery

- Base: BONES-SEED G1 tracker, then get-up fine-tuning (immune terminations,
  4–6 m/s pushes, lying resets).
- 2000-clip BONES flat subset: normalised return **0.912**, 6 failures.
- Get-up success: prone / supine / side **100%** (median 1.3–1.5 s), 0% knock-down
  at 4–6 m/s pushes (reported by the model card of the source run).
- Used for the combined-action demo video.
- The full training state (world model, critic, optimizers, sampler; ~221 MB) is
  **not** included. Publish it as a Hugging Face / GitHub Release asset if you
  need to resume training; use the model-card template in
  [docs/10-open-source-playbook.md](../docs/10-open-source-playbook.md).

### `policy_tracker_236k.pt` — low-VRAM tracking baseline

- BONES-SEED G1, paper observation protocol (`anchor_obs=False`), 12 GB GPU,
  256 envs, 12 h + 12 h resume.
- 2000-clip BONES subset: normalised return **0.8742**, 76 failures (3.8%).
- World model 8-step error 0.0048 (world model not included in this file).
- Exported with:

```bash
python scripts/export_policy.py logs/bones_seed_resume/ckpt_latest.pt \
  weights/policy_tracker_236k.pt
```

## Load

```python
from supermimic.eval.benchmark import load_policy_from_checkpoint

policy, cfg = load_policy_from_checkpoint("weights/policy_getup_260k.pt", "cpu")
print(cfg["env"]["future_frames"], cfg["policy"]["goal_dim"])
```

or use the CLI:

```bash
uv run python scripts/play.py --ckpt weights/policy_getup_260k.pt \
  --npz-dir data/npz/lafan1 --clips walk1_subject1 --viewer viser
```

## Inputs / outputs

- `obs` (930) = 10 frames × (joint_pos 29, joint_vel 29, base_ang_vel 3,
  projected_gravity 3, last_action 29), term-major, oldest → newest.
- `goal` (680) = 10 future frames × 68 (joint_pos 29, joint_vel 29, gravity 3,
  root ang vel 3, root lin vel 3, root height 1).
- `action` (29) in joint order; post-process `q_sp = q0 + alpha * action`.

See [docs/09-deployment.md](../docs/09-deployment.md) for the contract.

## License

The code that loads/runs these weights is MIT. The weights are trained on
BONES-SEED and are provided for **research use**; check the BONES-SEED terms
before commercial use. See [NOTICE](../NOTICE).
