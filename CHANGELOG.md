# Changelog

All notable changes to this reproduction are documented here.
The format is based on Keep a Changelog; this project uses `0.x` while the
reproduction protocol is still being refined.

## [0.1.0] - 2026-12-02

### Added

- From-scratch SuperMimic implementation on mjlab / MuJoCo Warp:
  world model, imagination/BPTT trainer, GAE critic, multi-clip motion library,
  return-based reset sampling, state I/O, Appendix-F benchmark.
- Data pipeline: BONES-SEED / LAFAN1 → 50 Hz `motion.npz` → compact fp16 library;
  combined-action builder with optional yaw alignment and blending.
- 12 GB single-GPU run: 12 h + 12 h resume, 2000-clip normalised return 0.8742.
- Get-up fine-tuning (immune terminations, pushes, lying resets) and a
  260k-iteration get-up policy.
- Headless CPU MuJoCo renderer (`scripts/render_rollout.py`), policy-only export
  (`scripts/export_policy.py`), minimal ONNX export (`scripts/export_onnx.py`).
- Documentation: paper notes, environment, data, training, evaluation,
  visualisation, deployment, open-source playbook, video/Bilibili guide,
  development log, FAQ, paper spec / reproduction plan / experiment log.
- CI (ruff + sensitive-info scan), issue/PR templates, citation, notice,
  security and contribution guides.

### Known limitations

- 12 GB result uses 256 environments and unfiltered BONES-SEED; it is not a
  strict paper reproduction (0.874 vs >0.90).
- No velocity interface, PPO baselines, real-robot validation or terrain/object
  interaction.
- Combined-action builder is reference-space only; continuous long roll-outs
  drift without global state estimation.
