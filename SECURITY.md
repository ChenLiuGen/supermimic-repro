# Security policy

## Supported versions

This is a research repository; security fixes are applied to `main` only.

## Reporting a vulnerability

Please **do not** open a public issue for:

- leaked API tokens / credentials,
- a dependency vulnerability with an exploit,
- a path that lets a crafted checkpoint/data file execute code.

Contact the maintainers privately (open a minimal issue asking for a private
channel, without details) or use GitHub's "Report a vulnerability" feature if
enabled.

Include:
- affected file/commit,
- reproduction steps,
- impact,
- suggested fix (if any).

## Secret handling

- Never commit `.env`, tokens, private keys or machine-specific paths.
- The repository ships `scripts/check_sensitive.py`; CI runs it on every push.
- If a token is committed, revoke it first, then rewrite history; deleting the
  file in a new commit is not enough.

## Model/data safety

Loading a PyTorch checkpoint can execute arbitrary code (`weights_only=False`
is used for training checkpoints). Only load checkpoints from a source you
trust. The policy-only files in `weights/` are plain state dictionaries plus
config, but the same caution applies.
