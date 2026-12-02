# Failures

One entry per failure, newest first. Fields: what happened, cause, fix, how it is now caught.

## 2. GP loop finished 35 points short on one seed (2026-12-01)
- **What happened:** 6 initial + 14 proposed experiments. Best regret by seed (0-4): 14.5, 3.8,
  0.7, 3.3, 35.6. Random search with 20 points: 27.3, 34.6, 34.3, 6.0, 8.0.
- **Cause:** seed 4 was climbing the flank of the main peak slowly, not stuck on the decoy; given
  20 more experiments it got within 2 points. At 20 points the fit had a short surfactant length
  scale (0.10) and noise at its lower bound (1e-5). Likely contributors, not isolated.
- **Fix:** none yet. The default GP is a reasonable baseline and tuning it on these seeds would
  bias the comparison.
- **Caught by:** nothing. The test compares the mean over 5 seeds, which passes despite this.
  Report per-seed results in Build 1, never only the mean.

## 1. The venv silently used Anaconda's Python (2026-12-01)
- **What happened:** `uv sync` built `.venv` on `/opt/anaconda3/bin/python3`.
- **Cause:** uv reuses any matching system interpreter by default.
- **Fix:** `python-preference = "only-managed"` in `pyproject.toml`.
- **Caught by:** `grep home .venv/pyvenv.cfg` should point inside uv's own directory.
