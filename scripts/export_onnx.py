"""Export a policy-only checkpoint to ONNX (optional; needs the ``onnx`` package).

The deployed policy is just the encoder + decoder:

    obs_hist (B, 930)  --\
                          >-- policy --> action (B, 29)
    goal      (B, 680) --/

The world model and critic are training-only and are *not* exported.  The
observation/goal scaling is baked into the PyTorch module (registered buffers),
so the ONNX graph expects the same raw, unnormalised inputs as the training
code.  Post-process the output as ``q_sp = q0 + alpha * action`` with the G1
action scale (see docs/09-deployment.md).

Example:
    python scripts/export_onnx.py weights/policy_getup_260k.pt policy.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from supermimic.eval.benchmark import load_policy_from_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()

    policy, cfg = load_policy_from_checkpoint(args.checkpoint, "cpu")
    goal_dim = int(cfg["policy"].get("goal_dim", 680))
    obs_dim = int(cfg["policy"]["history"]) * 93
    obs = torch.zeros(args.batch, obs_dim)
    goal = torch.zeros(args.batch, goal_dim)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        policy,
        (obs, goal),
        args.output,
        input_names=["obs", "goal"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "goal": {0: "batch"}, "action": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(
        f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB), obs {obs_dim}, goal {goal_dim}"
    )

    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed; skipping numerical parity check")
        return
    sess = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    o = np.random.randn(args.batch, obs_dim).astype(np.float32)
    g = np.random.randn(args.batch, goal_dim).astype(np.float32)
    y_onnx = sess.run(None, {"obs": o, "goal": g})[0]
    with torch.no_grad():
        y_torch = policy(torch.from_numpy(o), torch.from_numpy(g)).numpy()
    err = float(np.abs(y_onnx - y_torch).max())
    print(f"max |onnx - torch| = {err:.2e}")
    if err > 1e-4:
        sys.exit("ONNX parity check failed (>1e-4)")


if __name__ == "__main__":
    main()
