"""Render a trained G1 tracking policy in pure CPU MuJoCo (no CUDA, no viewer).

This is the headless counterpart of ``scripts/play.py``: it loads the same
policy-only checkpoint, rebuilds the mjlab G1 model, runs the policy at 50 Hz
and writes an MP4 with the reference motion drawn as a translucent blue
"skeleton ghost".  It is intended for CI / laptops / servers without a GPU or
an X server: MuJoCo's EGL or OSMesa backend does the offscreen rendering and
``imageio-ffmpeg`` encodes the video.

Why a separate script?
  * ``play.py`` needs mjlab's MuJoCo-Warp simulation (CUDA) and a viewer.
  * The policy itself is a small MLP; once the reference state has been reset,
    a CPU MuJoCo model with the same actuators / PD gains / solver settings
    reproduces the rollout closely enough for demo videos and regression
    screenshots.

Requirements:
    pip install imageio imageio-ffmpeg pillow
    # headless GL: MuJoCo's EGL backend (software Mesa also works)
    export MUJOCO_GL=egl

Example:
    python scripts/render_rollout.py \
        --ckpt weights/policy_getup_260k.pt \
        --npz data/npz/bones_seed_g1/combined_demo.npz \
        --segments docs/assets/combined_demo_segments.json \
        --out videos/combined_actions.mp4

The first frame of every segment is initialised from the reference (no reset
noise, no domain randomisation), matching the Appendix-F evaluation protocol.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

# Headless rendering must be selected before importing mujoco.
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg
from mjlab.entity import Entity
from PIL import Image, ImageDraw, ImageFont

from supermimic.envs.mdp.motion_library import RefState, goal_features
from supermimic.eval.benchmark import load_policy_from_checkpoint
from supermimic.kinematics.rotations import quat_apply_inverse

# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #

# 4 segments of data/npz/bones_seed_g1/combined_demo.npz:
#   walk with a 90 deg turn (67.5 s), jog (7.2 s), dance (9.2 s), jump (38.8 s).
# The exported demo uses the first 30 s of walking; the rest is kept for users
# who want the full sequence.  Frame counts are at 50 Hz.
DEFAULT_SEGMENTS = [
    {"name": "Walk + 90 deg turn", "start": 0, "steps": 1500, "distance": 2.3},
    {"name": "Jog", "start": 3373, "steps": 358, "distance": 2.5},
    {"name": "Dance", "start": 3731, "steps": 462, "distance": 2.5},
    {"name": "Jump", "start": 4193, "steps": 800, "distance": 2.8},
]

TITLE_BG = (12, 14, 20)
TEXT = (238, 238, 242)
MUTED = (165, 170, 182)
GHOST_RGBA = (0.10, 0.48, 1.0, 0.42)


def _font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for root in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "C:/Windows/Fonts"):
        p = Path(root) / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def _quat_ang_vel_to_body(q: np.ndarray, w_world: np.ndarray) -> np.ndarray:
    qq = torch.tensor(q, dtype=torch.float32)[None]
    ww = torch.tensor(w_world, dtype=torch.float32)[None]
    return quat_apply_inverse(qq, ww)[0].numpy()


def _build_model(render_width: int, render_height: int):
    """Build a standalone G1 model with a floor, grid and studio lights."""
    entity = Entity(get_g1_robot_cfg())
    spec = entity.spec

    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[5, 5, 0.05],
        rgba=[0.13, 0.14, 0.18, 1],
        friction=[1.0, 0.005, 0.0001],
    )
    for k in range(-10, 11):
        major = k % 5 == 0
        thick = 0.010 if major else 0.004
        rgba = [0.33, 0.35, 0.43, 1] if major else [0.24, 0.26, 0.33, 1]
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[5, thick, 0.002],
            pos=[0, k * 0.5, 0.002],
            rgba=rgba,
            contype=0,
            conaffinity=0,
        )
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[thick, 5, 0.002],
            pos=[k * 0.5, 0, 0.002],
            rgba=rgba,
            contype=0,
            conaffinity=0,
        )

    for pos, direction, diffuse in (
        ([3.0, -2.5, 4.0], [-0.5, 0.5, -1.0], [1.7, 1.55, 1.35]),
        ([-3.0, 2.5, 3.0], [0.5, -0.4, -1.0], [0.45, 0.55, 0.8]),
    ):
        light = spec.worldbody.add_light()
        light.pos = pos
        light.dir = direction
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        light.diffuse = diffuse
        light.specular = [0.25, 0.25, 0.25]

    model = entity.compile()
    model.opt.timestep = 0.005  # 4 physics substeps per 50 Hz control step
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.iterations = 10
    model.opt.ls_iterations = 20
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    model.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    model.opt.gravity[:] = [0.0, 0.0, -9.81]
    model.vis.headlight.active = 1
    model.vis.headlight.ambient[:] = [0.30, 0.30, 0.35]
    model.vis.headlight.diffuse[:] = [0.45, 0.45, 0.45]
    model.vis.global_.offwidth = render_width
    model.vis.global_.offheight = render_height

    # Evaluation protocol: foot friction 1.0, cosmetic materials brightened.
    for i in range(model.nmat):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, i) or ""
        if name == "black":
            model.mat_rgba[i] = [0.22, 0.23, 0.28, 1]
        elif name == "silver":
            model.mat_rgba[i] = [0.80, 0.82, 0.86, 1]
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if re.fullmatch(r"(left|right)_foot[1-7]_collision", name):
            model.geom_friction[i, 0] = 1.0
    return model


def _joint_mapping(model):
    """Map policy action columns (joint order) to MuJoCo actuator ids."""
    joint_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)
    ]
    actuated = list(range(1, model.njnt))  # 0 is the free joint
    names = [joint_names[i] for i in actuated]

    def scale_for(name: str) -> float:
        for pattern, scale in G1_ACTION_SCALE.items():
            if re.fullmatch(pattern, name):
                return scale
        raise KeyError(f"no G1 action scale for {name}")

    scales = np.asarray([scale_for(n) for n in names], dtype=np.float32)
    key = model.key_qpos[0]
    default = np.asarray([key[model.jnt_qposadr[i]] for i in actuated], dtype=np.float32)
    joint_to_actuator = {int(model.actuator_trnid[i, 0]): i for i in range(model.nu)}
    actuator_ids = np.asarray([joint_to_actuator[i] for i in actuated], dtype=np.int64)
    return actuated, scales, default, actuator_ids


class Rollout:
    def __init__(self, model, checkpoint: Path, npz: Path, device: str = "cpu"):
        data = np.load(npz)
        self.ref = {k: data[k] for k in data.files}
        self.n_frames = len(self.ref["joint_pos"])
        self.model = model
        self.data = mujoco.MjData(model)
        self.actuated, self.scales, self.default, self.actuator_ids = _joint_mapping(model)
        self.policy, self.cfg = load_policy_from_checkpoint(checkpoint, device)
        if self.cfg.get("env", {}).get("anchor_obs", False):
            raise SystemExit("this renderer supports goal_dim=680 checkpoints (anchor_obs=False)")
        self.future_frames = int(self.cfg.get("env", {}).get("future_frames", 10))
        self.default_t = torch.tensor(self.default, dtype=torch.float32)

        # Goal features for every reference frame (68-d each), computed with the
        # same function used by the training motion library.
        ref = RefState(
            root_pos_w=torch.tensor(self.ref["body_pos_w"][:, 0], dtype=torch.float32),
            root_quat_w=torch.tensor(self.ref["body_quat_w"][:, 0], dtype=torch.float32),
            joint_pos=torch.tensor(self.ref["joint_pos"], dtype=torch.float32),
            root_lin_vel_w=torch.tensor(self.ref["body_lin_vel_w"][:, 0], dtype=torch.float32),
            root_ang_vel_w=torch.tensor(self.ref["body_ang_vel_w"][:, 0], dtype=torch.float32),
            joint_vel=torch.tensor(self.ref["joint_vel"], dtype=torch.float32),
        )
        with torch.no_grad():
            self.goal_features = goal_features(ref, self.default_t).numpy().astype(np.float32)

        # Model body ids for the reference skeleton.
        self.body_names = [str(x) for x in self.ref["body_names"]]
        self.body_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.body_names
        ]
        self.body_index = {n: i for i, n in enumerate(self.body_names)}

        self.history = None
        self.last_action = np.zeros(29, dtype=np.float32)
        self.start = 0
        self.end = 0
        self._frames_done = 0

    # ------------------------------------------------------------------ reset
    def reset(self, start: int, end: int) -> None:
        self.start, self.end = int(start), int(max(start + 1, end))
        self._frames_done = 0
        f = self.start
        d = self.data
        d.qpos[:3] = self.ref["body_pos_w"][f, 0]
        d.qpos[3:7] = self.ref["body_quat_w"][f, 0]
        d.qpos[7:] = self.ref["joint_pos"][f]
        d.qvel[:3] = self.ref["body_lin_vel_w"][f, 0]
        d.qvel[3:6] = _quat_ang_vel_to_body(
            self.ref["body_quat_w"][f, 0], self.ref["body_ang_vel_w"][f, 0]
        )
        d.qvel[6:] = self.ref["joint_vel"][f]
        for k, a in enumerate(self.actuator_ids):
            d.ctrl[a] = self.default[k]
        mujoco.mj_forward(self.model, d)

        obs = self._obs()
        self.history = [
            np.repeat(obs[0:29][None], 10, 0),
            np.repeat(obs[29:58][None], 10, 0),
            np.repeat(obs[58:61][None], 10, 0),
            np.repeat(obs[61:64][None], 10, 0),
            np.zeros((10, 29), np.float32),
        ]
        self.last_action = np.zeros(29, np.float32)

    # ------------------------------------------------------------------ policy
    def _obs(self) -> np.ndarray:
        d = self.data
        jp = d.qpos[7:] - self.default
        jv = d.qvel[6:]
        av = d.qvel[3:6]
        q = d.qpos[3:7]
        g = quat_apply_inverse(
            torch.tensor(q, dtype=torch.float32)[None],
            torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32)[None],
        )[0].numpy()
        return np.concatenate([jp, jv, av, g])

    def _flatten_history(self) -> torch.Tensor:
        return torch.tensor(
            np.concatenate([h.reshape(-1) for h in self.history])[None], dtype=torch.float32
        )

    def _goal(self, frame: int) -> torch.Tensor:
        idx = np.minimum(np.arange(frame, frame + self.future_frames), self.end - 1)
        return torch.tensor(self.goal_features[idx].reshape(1, -1), dtype=torch.float32)

    @torch.no_grad()
    def step(self) -> np.ndarray:
        action = self.policy(
            self._flatten_history(), self._goal(self.start + self.frames_done())
        ).numpy()[0]
        for k, a in enumerate(self.actuator_ids):
            self.data.ctrl[a] = self.default[k] + action[k] * self.scales[k]
        for _ in range(4):
            mujoco.mj_step(self.model, self.data)
        obs = self._obs()
        self.history[0] = np.vstack([self.history[0][1:], obs[0:29]])
        self.history[1] = np.vstack([self.history[1][1:], obs[29:58]])
        self.history[2] = np.vstack([self.history[2][1:], obs[58:61]])
        self.history[3] = np.vstack([self.history[3][1:], obs[61:64]])
        self.history[4] = np.vstack([self.history[4][1:], action])
        self.last_action = action
        return action

    def frames_done(self) -> int:
        return int(getattr(self, "_frames_done", 0))

    def advance(self) -> None:
        self._frames_done = self.frames_done() + 1

    def root_error(self, frame: int) -> float:
        return float(
            np.linalg.norm(
                self.data.qpos[:3] - self.ref["body_pos_w"][min(frame, self.n_frames - 1), 0]
            )
        )


def _add_ghost(scene, model, rollout: Rollout, frame: int, alpha: float = GHOST_RGBA[3]) -> None:
    pos = rollout.ref["body_pos_w"][min(frame, rollout.n_frames - 1)]
    for k, bid in enumerate(rollout.body_ids):
        parent = int(model.body_parentid[bid])
        if parent == 0:
            continue
        parent_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent)
        if parent_name not in rollout.body_index:
            continue
        pi = rollout.body_index[parent_name]
        # The reference data has a few coincident body origins (pelvis/waist,
        # waist_roll/torso); a zero-length capsule produces an invalid
        # orientation matrix and can crash the renderer, so skip those.
        if float(np.linalg.norm(pos[pi] - pos[k])) < 1e-4:
            continue
        geom = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.018, pos[pi], pos[k])
        geom.rgba[:] = GHOST_RGBA[:3] + (alpha,)
        geom.transparent = True
        geom.castshadow = False
        geom.emission = 0.40


def _overlay(img: np.ndarray, title: str, subtitle: str, footer: str) -> np.ndarray:
    im = Image.fromarray(img).convert("RGB")
    draw = ImageDraw.Draw(im)
    w, h = im.size
    draw.rectangle([0, 0, w, 50], fill=TITLE_BG)
    draw.rectangle([0, h - 38, w, h], fill=TITLE_BG)
    draw.text((18, 10), title, font=_font(21, True), fill=TEXT)
    if subtitle:
        draw.text((w - 18, 15), subtitle, font=_font(15), fill=MUTED, anchor="ra")
    if footer:
        draw.text((18, h - 29), footer, font=_font(15), fill=(222, 224, 230))
    return np.asarray(im)


def _title_card(
    width: int, height: int, index: int, total: int, segment: dict, note: str
) -> np.ndarray:
    im = Image.new("RGB", (width, height), TITLE_BG)
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, width, 6], fill=(28, 120, 255))
    draw.text(
        (60, height // 2 - 95),
        f"{index:02d} / {total:02d}",
        font=_font(26, True),
        fill=(90, 160, 255),
    )
    draw.text((60, height // 2 - 45), segment["name"], font=_font(42, True), fill=TEXT)
    draw.text((60, height // 2 + 25), segment.get("description", note), font=_font(20), fill=MUTED)
    draw.text(
        (60, height - 70),
        "Unitree G1  |  CPU MuJoCo rollout  |  solid = policy, blue = reference",
        font=_font(16),
        fill=(120, 126, 140),
    )
    return np.asarray(im)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ckpt", type=Path, default=Path("weights/policy_getup_260k.pt"))
    ap.add_argument("--npz", type=Path, default=Path("data/npz/bones_seed_g1/combined_demo.npz"))
    ap.add_argument("--out", type=Path, default=Path("videos/combined_actions.mp4"))
    ap.add_argument(
        "--segments",
        type=Path,
        default=None,
        help="JSON list; omit for the built-in 4-segment demo",
    )
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=int, default=25, help="output fps (50 Hz control is subsampled)")
    ap.add_argument(
        "--start", type=int, default=None, help="render a single segment from this frame"
    )
    ap.add_argument("--steps", type=int, default=None, help="number of control steps for --start")
    ap.add_argument("--no-ghost", action="store_true")
    ap.add_argument("--no-titles", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not args.ckpt.exists():
        raise SystemExit(
            f"checkpoint not found: {args.ckpt}\nDownload one from the README or train a policy first."
        )
    if not args.npz.exists():
        raise SystemExit(f"reference motion not found: {args.npz}\nSee docs/05-data-pipeline.md.")

    if args.segments:
        segments = json.loads(args.segments.read_text())
    elif args.start is not None:
        segments = [{"name": "Segment", "start": args.start, "steps": args.steps or 500}]
    else:
        segments = DEFAULT_SEGMENTS

    model = _build_model(args.width, args.height)
    renderer = mujoco.Renderer(model, args.height, args.width)
    rollout = Rollout(model, args.ckpt, args.npz, device=args.device)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.elevation = -14.0
    cam.azimuth = 135.0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        args.out,
        fps=args.fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=None,
    )
    render_every = max(1, round(50 / args.fps))
    t0 = time.time()
    report = {"checkpoint": str(args.ckpt), "npz": str(args.npz), "fps": args.fps, "segments": []}

    for si, seg in enumerate(segments, 1):
        start = int(seg["start"])
        end = min(rollout.n_frames, start + int(seg["steps"]))
        rollout.reset(start, end)
        if not args.no_titles:
            card = _title_card(args.width, args.height, si, len(segments), seg, "policy rollout")
            for _ in range(args.fps):
                writer.append_data(card)
        cam.distance = float(seg.get("distance", 2.4))
        errors = []
        frames = 0
        for step in range(end - start):
            rollout.step()
            rollout.advance()
            frame = start + step
            if step % render_every == 0:
                cam.lookat[:] = [rollout.data.qpos[0], rollout.data.qpos[1], 0.90]
                renderer.update_scene(rollout.data, camera=cam)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
                if not args.no_ghost:
                    _add_ghost(renderer.scene, model, rollout, frame)
                img = renderer.render()
                err = rollout.root_error(frame)
                errors.append(err)
                footer = (
                    f"frame {frame:04d}/{rollout.n_frames}   t={step * 0.02:5.2f}s   "
                    f"root error {err:.3f} m   blue = reference"
                )
                title = f"G1 whole-body tracking  |  {seg['name']}"
                writer.append_data(_overlay(img, title, f"{si}/{len(segments)}", footer))
                frames += 1
            if rollout.data.qpos[2] < 0.30:
                print(
                    f"[warn] segment {si} terminated early at step {step} (pelvis z={rollout.data.qpos[2]:.2f})"
                )
                break
        report["segments"].append(
            {
                "name": seg["name"],
                "start": start,
                "steps": end - start,
                "rendered_frames": frames,
                "mean_root_error_m": float(np.mean(errors)) if errors else None,
                "final_root_error_m": float(errors[-1]) if errors else None,
            }
        )
        print(
            f"[info] segment {si}/{len(segments)} {seg['name']}: {frames} frames, "
            f"mean root err {np.mean(errors) if errors else float('nan'):.3f} m, "
            f"elapsed {time.time() - t0:.1f}s"
        )

    writer.close()
    report["elapsed_s"] = round(time.time() - t0, 1)
    report_path = args.out.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[done] wrote {args.out} and {report_path} in {report['elapsed_s']} s")


if __name__ == "__main__":
    main()
