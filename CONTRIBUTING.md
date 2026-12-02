# Contributing

Thanks for helping improve this reproduction. The project is research code, but
we try to keep it reproducible, reviewable and safe to publish.

## Development setup

```bash
git clone https://github.com/YOUR_GITHUB_USER/supermimic-repro.git
cd supermimic-repro
uv sync
uv sync --group render   # optional, for video/GIF
```

Training needs an NVIDIA GPU (MuJoCo Warp). CPU-only checks:

```bash
env -u PYTHONPATH uv run pytest -q tests/test_g1_fk.py tests/test_analytic_heads.py
uvx ruff check .
uvx ruff format --check .
python scripts/check_sensitive.py --root .
```

## What to contribute

- Bug fixes with a minimal reproduction.
- Documentation corrections (especially version/dimension/number errors).
- Reproducibility improvements (seeds, configs, data cards, benchmarks).
- New evaluation scenarios that reuse the Appendix-F protocol.
- Performance improvements with before/after numbers.

Please open an issue first for large changes (new robot, new training objective,
new dataset).

## Pull requests

1. Fork and create a topic branch: `feat/...`, `fix/...`, `docs/...`.
2. Keep the diff focused. Do not mix refactors with behavior changes.
3. Add/update tests for code changes; update the relevant doc for behavior
   changes.
4. Record the command + result in the PR description.
5. Make sure `scripts/check_sensitive.py` passes. Do not commit `data/`,
   `logs/`, `.venv/`, full checkpoints, tokens or personal paths.
6. Use Conventional Commits for the PR title, e.g.
   `fix(eval): count clip_end as timeout, not failure`.

## Style

- Python 3.12, 100-column lines, `ruff` (see `pyproject.toml`).
- Prefer explicit shapes/dtypes in docstrings for tensor code.
- Comments explain *why*, not *what*.
- Chinese and English are both welcome in docs; keep code comments in English.

## Data and weights

- Never commit datasets or full training checkpoints.
- Policy-only checkpoints (<100 MB) may go in `weights/` with a model card and
  SHA256.
- Larger artifacts go to Hugging Face or a GitHub Release; link them in
  `weights/README.md`.

## Reporting security issues

See [SECURITY.md](SECURITY.md). Do not open a public issue for a leaked token.

## Code of conduct

By participating, you agree to follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
