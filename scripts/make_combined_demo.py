"""Concatenate several G1 motion clips into one reference sequence.

This is the tool used to build ``combined_demo.npz`` (walk -> jog -> dance ->
jump).  Two alignment modes are supported:

  * ``--yaw-align``: rotate every clip so its initial root yaw matches the
    previous clip's final root yaw.  Without it, a 90-degree turn in the next
    clip appears as an instantaneous heading jump.
  * ``--blend-frames N``: cross-fade the first N frames of each new clip with
    the last pose of the previous clip (joint positions, body positions and
    quaternions).  This softens the hard splice; it is a reference-space blend,
    not a physically consistent transition.

The output keeps the same schema as the input npz files, so it can be fed to
``scripts/play.py`` or ``scripts/render_rollout.py`` directly.

Example:
    python scripts/make_combined_demo.py \
        --npz-dir data/npz/bones_seed_g1 \
        --clips Turn_Start_Walk_0090_001__A017,jog_arc_cw_loop_001__A045,dance_basic_chaines_180_R_fast_002__A307,Jump_002__A017 \
        --out data/npz/bones_seed_g1/combined_demo.npz --yaw-align
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _yaw(q: np.ndarray) -> float:
    """Yaw (rotation about world Z) of a wxyz quaternion."""
    r = Rotation.from_quat(np.asarray(q, dtype=np.float64)[[1, 2, 3, 0]])
    return float(r.as_euler("zyx", degrees=False)[0])


def _rotate_clip(clip: dict, yaw: float) -> dict:
    """Rotate a clip about world Z by ``yaw`` around its own root origin."""
    if abs(yaw) < 1e-9:
        return clip
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    out = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in clip.items()}
    out["body_pos_w"] = clip["body_pos_w"] @ rz.T
    out["body_lin_vel_w"] = clip["body_lin_vel_w"] @ rz.T
    out["body_ang_vel_w"] = clip["body_ang_vel_w"] @ rz.T
    rot = Rotation.from_matrix(rz.astype(np.float64))
    for body in range(clip["body_quat_w"].shape[1]):
        rq = Rotation.from_quat(clip["body_quat_w"][:, body][:, [1, 2, 3, 0]])
        out["body_quat_w"][:, body] = (rot * rq).as_quat()[:, [3, 0, 1, 2]].astype(np.float32)
    # joint_pos / joint_vel are body-local, unchanged.
    return out


def _translate_xy(clip: dict, dx: float, dy: float) -> dict:
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in clip.items()}
    out["body_pos_w"][:, :, 0] += dx
    out["body_pos_w"][:, :, 1] += dy
    return out


def _slerp_rows(q0: np.ndarray, q1: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Slerp between two (4,) wxyz quaternions for each u in [0,1]."""
    r0 = Rotation.from_quat(q0[[1, 2, 3, 0]])
    r1 = Rotation.from_quat(q1[[1, 2, 3, 0]])
    out = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))(u).as_quat()
    return out[:, [3, 0, 1, 2]].astype(np.float32)


def _blend(prev: dict, nxt: dict, n: int) -> dict:
    """Cross-fade the first n frames of ``nxt`` onto the last pose of ``prev``."""
    if n <= 0:
        return nxt
    n = min(n, nxt["joint_pos"].shape[0])
    u = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in nxt.items()}
    for key in ("joint_pos", "body_pos_w", "body_lin_vel_w", "body_ang_vel_w", "joint_vel"):
        if key not in nxt:
            continue
        prev_last = prev[key][-1]
        if prev_last.ndim == 1:  # (D,) joint-space
            out[key][:n] = (1 - u) * prev_last[None] + u * nxt[key][:n]
        else:  # (B,D) body-space
            out[key][:n] = (1 - u[..., None]) * prev_last[None] + u[..., None] * nxt[key][:n]
    if "body_quat_w" in nxt:
        prev_q = prev["body_quat_w"][-1]  # (B,4)
        for b in range(prev_q.shape[0]):
            out["body_quat_w"][:n, b] = _slerp_rows(prev_q[b], nxt["body_quat_w"][0, b], u[:, 0])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--npz-dir", type=Path, required=True)
    ap.add_argument("--clips", required=True, help="comma-separated clip stems (without .npz)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--yaw-align",
        action="store_true",
        help="rotate each clip to match the previous clip's final yaw",
    )
    ap.add_argument(
        "--blend-frames", type=int, default=0, help="cross-fade the first N frames of each new clip"
    )
    args = ap.parse_args()

    names = [n.strip() for n in args.clips.split(",") if n.strip()]
    clips = []
    for name in names:
        path = args.npz_dir / f"{name}.npz"
        if not path.exists():
            raise SystemExit(f"missing clip: {path}")
        with np.load(path) as d:
            clips.append({k: d[k] for k in d.files})
        print(f"loaded {name}: {clips[-1]['joint_pos'].shape[0]} frames")

    body_names = clips[0]["body_names"]
    joint_names = clips[0]["joint_names"]
    for name, c in zip(names, clips, strict=False):
        if list(c["body_names"]) != list(body_names) or list(c["joint_names"]) != list(joint_names):
            raise SystemExit(f"{name}: body/joint names do not match the first clip")

    merged = [clips[0]]
    for i in range(1, len(clips)):
        cur = clips[i]
        if args.yaw_align:
            prev_end_yaw = _yaw(merged[-1]["body_quat_w"][-1, 0])
            cur_start_yaw = _yaw(cur["body_quat_w"][0, 0])
            cur = _rotate_clip(cur, prev_end_yaw - cur_start_yaw)
        prev_end = merged[-1]["body_pos_w"][-1, 0, :2]
        cur_start = cur["body_pos_w"][0, 0, :2]
        cur = _translate_xy(cur, prev_end[0] - cur_start[0], prev_end[1] - cur_start[1])
        if args.blend_frames > 0:
            cur = _blend(merged[-1], cur, args.blend_frames)
        merged.append(cur)

    out = {}
    for key in merged[0]:
        value = merged[0][key]
        if isinstance(value, np.ndarray) and value.ndim > 0:
            out[key] = np.concatenate([c[key] for c in merged], axis=0)
        else:
            out[key] = value
    out["source"] = np.array(" + ".join(names))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    frames = out["joint_pos"].shape[0]
    print(
        f"saved {args.out}: {frames} frames ({frames / 50 / 60:.2f} min @50Hz), yaw_align={args.yaw_align}, blend={args.blend_frames}"
    )


if __name__ == "__main__":
    main()
