# hurricane-intensity

Estimates a tropical cyclone's wind from one GOES infrared frame. Public repo. `main` is live: Vercel deploys `site/`
to hurricane.johnazer.com on every push to `main`. The headline (9.78 kt on the 2025 Atlantic storms) is final.
The follow-up research, tc-analogs-public, imports this package at commit
3e8d038 on `feature/pdal-v1`. Never delete that branch or rewrite its history.

## Layout

- `src/hurricane_intensity/`: `pipeline.py` (one storm: HURDAT2 track, nearest scan, crop, manifest), `dataset.py`
  (`TCDataset`), `hurdat2.py`, `goes_index.py`, `crop.py`, `projection.py`, `splits.py`
- `scripts/`: the ones in use are `build_batch.py`, `train.py`, `evaluate.py`, `ensemble_eval.py`, `check.py`,
  `backup_protected.py`, `export_site_v2.py` and `build_ian_atlas.py`. `run_*.py`, `analyze_*.py` and the rest are the
  record of finished experiments: don't refactor or reuse them.
- `results/*/findings.md` hold the numbers, `logs/decisions.md` the reasons, `reports/site_v2/sources.md` the source
  of every number on the page
- `site/`: static, no build step. `index.html`, `style.css`, `player.js`

## Run

- `python scripts/check.py --portable`: any clone, about 30 s. Without that flag it needs John's PC, which holds
  `data/`, `models/` and the gitignored `COORDINATOR.md`.
- `python -m http.server -d site 8080` shows the page.
- `python scripts/backup_protected.py <folder on another disk>` after any new frozen model.

## Rules

- Held-out storms stay held out: don't open, score or summarize anything under `data/hep_sealed`, the storms in
  `storms_holdout_hep.txt`, or their notes (`reports/v2_survey/hep/`, `reports/decisions/HEP.md`, `N1.md`). Don't
  rerun the 2025 test.
- `snapshots/` holds the unread 2026 storm records, a backup answer key for the next test. Never open, print or summarize
  those files; only the 2026-2027 protocol's step 4 may.
- Never change a published number without a findings file that says so.
- `train.py`, `dataset.py`, `crop.py`, `excluded_crops.txt` and the storm lists are pinned by hash in the frozen
  recipe (`scripts/run_v2_recipe.py`). Changing one needs John's yes.
- `site/` may change only with John's approval: `check.py` compares it with the last commit in `REVIEWED_SITE_SHAS`, and
  `tests/test_check_i6.py` repeats that list.

## Page design

- Paper background, Newsreader for reading, IBM Plex Mono for numbers. Ink is the truth, rust (`--model`) is the
  model, everywhere. No other accent.
- The page is two projects, told apart everywhere: Part 1 (wind now, this repo) and Part 2 (24-hour change, `#v2`,
  tc-analogs-public). Each has one headline number, 9.78 and 13.47, and they are never compared. Don't write "v1" or
  "v2" on the page, and use plain words: image, NOAA's record, average error, ten networks.
- Minimal on the surface: a section states its finding, and `<details>` holds the evidence. A limitation that changes
  how a result reads stays on the surface.
- Every chart prints its numbers beside the marks. Motion shows data (the storm playing, bars growing once), respects
  reduced motion and never hides a value.
- The HTML must be right without JavaScript: it shows Ian's peak frame and its readings.

## Traps

- `results/heldout_predictions.csv` is the original single model. The page shows the ensemble
  (`results/ensemble/expanded10_h9.csv`).
- `TCDataset` reads `./excluded_crops.txt` from the current folder and drops missing crops without an error. Run
  everything from the repo root and check the printed count.
- Manifests and `excluded_crops.txt` use Windows backslashes, so data built on Linux or macOS won't match the exclusions.
- The site player's sheet layout is written in both `build_ian_atlas.py` and `player.js`; a test compares them.
