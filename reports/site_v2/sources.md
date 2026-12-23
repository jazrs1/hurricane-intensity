# Site v2: where each number comes from

Every number that this rewrite added or changed in `site/index.html`, with the committed file and line it comes from (or the CSV and the computation). Abbreviations:
- F = `results/final_2025/findings.md` (the 2025 test, run once);
- E = `results/ensemble/findings.md` (the ensemble on H9);
- D = `logs/decisions.md`;
- X = the printed output of `scripts/export_site_v2.py`, which reads `results/ensemble/expanded10_h9.csv`.

Numbers this rewrite didn't touch (Michael's frames, the method steps 01–05 and the Grad-CAM section) are unchanged from the previous page.

## Header, metrics, standfirst

| Page text | Value | Source |
|---|---|---|
| meta description, metric 1, Results lead | 9.78 kt ensemble MAE, 2025 | F:42 (`ensemble_2025_metrics.csv`, overall MAE 9.775…) |
| meta description, metric 2, Results lead | 12.13 kt, original model (best_model.pt), same frames | F:42; D:2121 |
| metric 3 | −15.7 kt bias at category 5, 2025 | F:70 (−15.75) |
| standfirst | 2,081 crops after exclusion | D:1443–1445 ("Actual counts after exclusion … expanded training: 2081") |
| standfirst | 19 storms | D:1476 ("storms (9 / 19)") |
| standfirst | 2018–2024 | `storms_train_expanded.txt` minus `storms_val_expanded.txt`: the ATCF-ID years run 2018–2024 |
| method 06 | ten seeds, validation-selected, equal-weight mean, frozen by hash | E:10, E:14, E:16 |
| method 02, Results lead | GOES-19 for 2025 | F:29, F:128 |

## Results

| Page text | Value | Source |
|---|---|---|
| lead | six storms, 1,045 frames | F:29 |
| category table, frames | 22 / 456 / 166 / 129 / 84 / 137 / 51 | F:35 |
| category table, MAE, bias and original MAE | | F:64–70 (bias 2025, MAE 2025, best_model.pt MAE) |
| category caption | "better or equal in every category" | F:58 |
| storm table | frames, MAE, original MAE | F:85–90 |
| storm caption | spread 6.1–11.7 kt; 1.2 kt change from H9 | F:129, F:52 (+1.20 at F:42) |
| scatter caption | 1,752 frames, nine storms, 315 fixes | X ("H9: 1752 frames, 9 storms, 315 fixes"); E:18 |
| scatter caption | H9 years 2020–2024, GOES-16 | `expanded10_h9.csv`: the minimum `sample_time` year per storm is 2020–2024, and every `source_key` is `_G16_` |
| scatter caption | 8.57 kt, optimistic | E:28; E:3–6 (exploratory, the configuration H9 favoured) |

## Ian scrubber

| Page text | Value | Source |
|---|---|---|
| frames | 197, the `pred` of each from the ensemble | X ("ian.json: 197 frames"); the script checks time, truth and label kind against ian.json |
| "within about seven knots on average" before the peak | MAE 6.93 | X |
| "at the 140-knot peak on 28 September it reads 118" | 140 kt, 118.0 | X |
| "highest reading anywhere is 126" | 126.0 | X |
| "about eleven knots low" after the peak | bias −11.42 | X |

## Where it fails

| Page text | Value | Source |
|---|---|---|
| category 5: about 16 kt low on 2025, 19 on H9 | −15.75, −18.85 | F:70; E:45 |
| a shared bias survives the average | | E (Reading: ensemble bias = member mean) |
| Melissa peak 165 kt; training max 160 | | D:2105–2106 |
| eight frames above 160 kt got 133–143 | | F:107 |
| can't be separated from the general Cat 5 shortfall | | F:113–114 |
| weak systems: TD about +8, TS about +4, 2025 | +7.59, +3.62 | F:64–65 |
| Category 3 worst below Cat 5, 15.3 | | F:74 |
| 2025 is 1.2 kt higher than H9; GOES-19 vs GOES-16 confounded | | F:52, F:126–128 |

## What changed in phase 2

| Page text | Value | Source |
|---|---|---|
| 33 reruns, mean 10.05 kt, one in 33 at or below 9.00 | | D:403–405 |
| 19 storms instead of 9: −1.6 kt overall on the nine held-out development storms (H9), high-end bias +5.4 kt, all three tests pass | | `results/storms/findings.md`:23, 29, 30; D:1476 |
| more storms and more frames confounded | | D:1562–1565 |
| 19 → 50 storms, same budget: +0.53 kt, not significant, under-trained | | D:2481, D:2483; `reports/v2_survey/n5/design.md`:25 |
| four times longer: −0.99 kt over 20 paired seeds, on H9 | | D:2850 |
| new ensemble frozen; tested only in 2026–2027 | | D:3511; D:3616 |
| Cat 5 about 19 kt low on H9 | −18.85 | E:45 |
| East Pacific work under way; test set sealed under a fixed protocol | | D:3638 (the East Pacific HURDAT2 download plan); D:3343 ("H-EP stays sealed under protocol.md 3901f4cf") |
| phase-2 design, script and thresholds committed before training; output reported as printed; a separate AI review session (hc-adversary) tries to break each design and recomputes | | `results/storms/findings.md`:3–6 (script hash at launch); D:2837 ("pre-registered analysis, unedited"); D:2510 ("An independent recompute reproduces every number") |

## Figures

`scripts/export_site_v2.py` regenerates `site/figures/heldout_scatter.png` and `heldout_scatter_narrow.png` (in `make_scatter.py`'s style and at the same pixel sizes) and the `pred` fields of `site/frames/ian.json`, from `results/ensemble/expanded10_h9.csv` only. It runs no model, and reads no 2025, East Pacific or 2026 data. The Ian frame PNGs and every Grad-CAM image are unchanged; the Grad-CAM section is labelled as the original model (best_model.pt).

## README

`README.md` (rewritten to match the site at a410230). Same abbreviations as above, plus S = `results/storms/findings.md`. Where a README number is also on the site, the site row above is the source and is named here.

| README text | Value | Source |
|---|---|---|
| intro | ten networks, averaged | E:10, E:14 (seeds 0–9); site "method 06" row |
| intro | 2,081 crops, 19 storms, 2018–2024, after exclusion | site "standfirst" rows; S:151 |
| intro, results | six 2025 storms, 1,045 frames, GOES-19 | F:29; site "lead" row |
| intro | 9.78 kt vs 12.13 kt, same frames | F:42; site "metric 1/2" rows |
| intro, where it fails | category 5 about 16 kt low (2025), 19 kt (H9) | F:70 (−15.75); E:45 (−18.85) |
| Michael figure | category 5 at landfall; middle label interpolated | site Michael caption (unchanged from the previous page) |
| dataset | 10-minute scan window, 600 km box | `src/hurricane_intensity/config.py`:69, 71 |
| dataset | resized to 224 by 224 | site method step 02 |
| model | 180–320 K, labels / 185 kt | `src/hurricane_intensity/dataset.py`:9–10, 147 |
| model | L1, Adam 1e-4, batch 32, 25 epochs, validation-selected checkpoint | S:151 (25 x 66), S:155–157 |
| model | frozen by hash | E:14–16 (`members_sha256.txt`) |
| splits | training 19 storms, 2,081 frames | D:1443–1445; S:151 |
| splits | validation 5 storms, 940 frames | S:157–158; D:1446 |
| splits | H9 9 storms, 1,752 frames | E:18; S:158 |
| splits | 2025 test 6 storms, 1,045 frames | F:29; `storms_test_2025.txt` |
| splits | H9 8.57 kt, optimistic | E:28; site "scatter caption" row |
| testing | frozen and checked by hash before the run, run once | F:3–9 |
| results table | frames, MAE, bias, original MAE by category | F:35, F:64–70; site "category table" rows |
| results caption | better or equal in every category | F:58 |
| where it fails | Melissa 165 kt, training max 160, eight frames above 160 got 133–143 | D:2105–2106; F:107 |
| where it fails | weak systems about +8 / +4 kt | F:64–65 |
| where it fails | 2025 1.2 kt above H9; GOES-19 vs GOES-16 | F:42, F:52, F:126–128 |
| phase 2 | 9.00 lucky run; 33 reruns, mean 10.05, one in 33 | D:403–405; site "33 reruns" row |
| phase 2 | 19 vs 9 storms: −1.6 kt, +5.4 kt high-end bias, three tests pass | S:23, 29, 30; site row |
| phase 2 | 19 → 50 storms: +0.53 kt, not significant, under-trained | D:2481, D:2483; site row |
| phase 2 | four times longer: −0.99 kt, 20 paired seeds, on H9; new ensemble frozen, tested only in 2026–2027 | D:2850; D:3511; D:3616; site rows |
| phase 2 | East Pacific in progress; test set sealed | D:3638; D:3343; site row |
| phase 2 | pre-registration (phase 2 only); separate AI review session recomputes | site "phase-2 design" row |
| reproducing | Python 3.12 or later; `is_junction` | `pyproject.toml`:9; `check_nan.py`:44 |
| reproducing | FAST under 3 minutes, no network; `--full` | `scripts/check.py`:4–5 |
| reproducing | phase-2 storms at 3-hourly sampling | `storms_train_expanded.txt`:1–2 |
| reproducing | PyTorch, torchvision, matplotlib unpinned | `requirements.txt`, `requirements-dev.txt` (neither lists them) |

Removed from the previous README as superseded or untraced: the 9.00 / 9.50 kt headline and its category table, 15 storms and 2,092 crops, the crop-shape ranges, the six-NaN-crop account, the Dvorak comparison, the training GPU and Python 3.13, the category 1 analysis, and the class-imbalance plan under "What I would do next".

## Page rebuild, December 2026 (branch audit-opus-5-6)

The page was rebuilt around the storm player. Every number carried over keeps its source above; `tests/test_site_numbers.py` checks the two 2025 tables, the headline figures and Ian's readings against the committed CSVs. What is new on the page:

| Page text | Value | Source |
|---|---|---|
| player, still frame | 28 Sep 12Z, best track 140, model 118 | `site/frames/ian.json` frame 139 |
| forest plot | −1.74 [−2.21, −1.29]; −1.50 [−2.29, −0.78]; East Pacific −2.09 [−3.15, −1.16]; Atlantic −0.58 [−1.58, +0.34] | tc-analogs-public `docs/results/verify_v1.md`, `test_results.md`, `test_results_by_basin.md` |
| 24-hour error bars | NHC 8.34 (523 cases); SHIPS-data model 11.72, with similar storms 11.87, similar storms alone 13.29, no change 15.97 (512 cases) | tc-analogs-public `docs/results/test_results.md`, "Baselines" |
| "my own stand-in, not the operational SHIPS forecast" | gradient-boosted trees on SHIPS developmental predictors at t = 0 and best-track intensity | tc-analogs-public `report/tc_analogs_report.pdf`, section 3 |
| "Eleven of its 43 storms were not new" | six in v1: AL022024, AL122024 (`storms_holdout_h9.txt`); AL042024, AL092024, AL142024, AL182024 (`storms_train_expanded.txt`). Five in the N5 experiment: AL052024, AL062024, AL102024, AL132024, AL162024 (`storms_train_n5_atlantic.txt`) | those lists against tc-analogs-public `configs/analog_splits.json` "test"; AL012024 is also in both but has no usable test window |

`scripts/build_ian_atlas.py` packs the frame PNGs into `site/frames/ian-N.webp` (lossy, about 1.8 of 255 gray levels mean error); the Michael frames are still the exact network input.

## Part 1 and Part 2, 23 December 2026

The page was reworded and reordered as two parts. No number changed. "Best track" became "NOAA record", "frames" became "images", "original model" became "first network" and "ensemble" became "ten networks". The forest plot now shows how much better the similar storms were, so its signs are flipped: 1.74 [1.29, 2.21], 1.50 [0.78, 2.29], East Pacific 2.09 [1.16, 3.15], Atlantic 0.58 [-0.34, 1.58]. The 7.79 kt side test moved into "What didn't work". New text: "the last six hours of images" is the two history frames at 3 h steps in tc-analogs-public's `final_config.yaml`.
