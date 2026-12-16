# FASTENER (vendored)

- Source: https://github.com/E3-JSI/FASTENER
- Commit: 9b80988603890a6d2aa8c88ffdc0ea23bc8c1af9 (master, fetched 2026-12-16)
- License: MIT (see `LICENSE`)
- Paper: Entropy 2020, 22(11), 1198, https://doi.org/10.3390/e22111198

Only the runtime modules are copied, unmodified: `fastener.py`, `item.py`, `evaluators.py`, `fast_mi.py`,
`random_utils.py`, `seeding.py`, `guidance.py` (flat imports; the directory is put on `sys.path` by
`foundation_models.feature_selection`). The repository's docs, tests and example scripts are not vendored.

To update: re-clone, copy the same files, change the commit above, run `uv run pytest tests/test_feature_selection.py`.
