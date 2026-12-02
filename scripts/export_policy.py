"""Export a policy-only checkpoint from a full SuperMimic training checkpoint.

The training checkpoint contains the world model, critic, optimizers, replay
sampler state and the policy.  Deployment, playback and the headless renderer
only need ``iteration``, ``policy`` and ``config``; this script strips the rest
so the file is small enough to publish (about 36 MB for the G1 policy).

Example:
    python scripts/export_policy.py logs/bones_seed_resume/ckpt_latest.pt \
        weights/policy_tracker_236k.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path, help="full training checkpoint (.pt)")
    ap.add_argument("output", type=Path, help="destination policy-only .pt")
    ap.add_argument("--iteration", type=int, default=None, help="override the recorded iteration")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if "policy" not in ck or "config" not in ck:
        raise SystemExit(f"{args.checkpoint} is not a SuperMimic training checkpoint")
    out = {
        "iteration": int(args.iteration if args.iteration is not None else ck.get("iteration", -1)),
        "policy": ck["policy"],
        "config": ck["config"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)
    size = args.output.stat().st_size / 1e6
    print(f"wrote {args.output} ({size:.1f} MB, iteration {out['iteration']})")


if __name__ == "__main__":
    main()
