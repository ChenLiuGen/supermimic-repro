# Documentation assets

| File | Used by | Notes |
|---|---|---|
| `combined_actions.gif` | README hero, Pages | 8 s preview, 480×270, ~4 MB |
| `combined_actions.mp4` | Pages / videos | 960×540, 25 fps, H.264, ~58 s |
| `combined_actions_poster.png` | Pages `<video poster>` | first motion frame |
| `combined_actions.json` | reports | per-segment root error + checkpoint |
| `combined_demo_segments.json` | `render_rollout.py --segments` | 4 segments |
| `bilibili_cover.png` | Bilibili upload | 1920×1080 cover |
| `social_preview.png` | GitHub social preview | 1280×640 |

## Provenance

All assets are rendered by `scripts/render_rollout.py` from
`weights/policy_getup_260k.pt` and a locally built
`data/npz/bones_seed_g1/combined_demo.npz`. They contain no paper figures or
third-party footage.

Regenerate:

```bash
MUJOCO_GL=egl uv run --group render python scripts/render_rollout.py \
  --ckpt weights/policy_getup_260k.pt \
  --npz data/npz/bones_seed_g1/combined_demo.npz \
  --segments docs/assets/combined_demo_segments.json \
  --out videos/combined_actions.mp4
```

The GIF is generated from the first 8 s of that MP4 (see
`docs/08-visualization.md` §3.1).
