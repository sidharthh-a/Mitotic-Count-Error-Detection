# Seed-7 Replication Results (`source_cov_seed7` + `pilot_v3_seed7`)

- **Source run folder (Drive)**: `outputs/runs/20261223-224427_source_cov_seed7_s7` (`1gpHH1tX5DKZ9v4GBcNQbr_SeB6Oslu5u`)
- **Experiment folder (Drive)**: `outputs/experiments/20261223-230739_pilot_v3_seed7` (`1X56mCdk7XU62ITTXiB6xcXty2U0faQxF`)
- **Scope**: Read-only factual report. No training, no new inference, no code/config/notebook/Drive changes, no pooling or averaging across seeds, and no claims of statistical superiority. Values that cannot be read from Drive are marked **not available** with the reason.

---

## 1. Protocol Check

Artifacts: `20261223-224427_source_cov_seed7_s7/config.json`, `20261223-230739_pilot_v3_seed7/config.json`, `20261221-143224_source_cov_s20261026/selection/selection.json`, `20261221-192826_pilot_v3/config.json`.

### Diff vs `source_cov` (`20261221-143224_source_cov_s20261026`)
| Field | Seed `20261026` | Seed `7` |
| --- | --- | --- |
| `project.seed` | `20261026` | `7` |
| Run folder / tag | `20261221-143224_source_cov_s20261026` | `20261223-224427_source_cov_seed7_s7` |
| `fingerprint` | `f6090531115731b8dfe5d17180f45f57a4a1fdca40c26539a1a38474af9a00b1` | `9a454a93400e1edd765c3d737c72fedb90d7efabfcf476cff64a679a148b4754` |
| All other `training` / model / data / eval fields | Identical | Identical (`updates=1500`, `checkpoint_every=250`, `batch_size=2`, `lr_head=0.0005`, `lr_backbone=5e-05`, `positive_crops=true`, `positive_crop_jitter_px=128`, `deterministic=true`, `replay_probability=0.0`) |

### Diff vs `pilot_v3` (`20261221-192826_pilot_v3`)
| Field | Seed `20261026` | Seed `7` |
| --- | --- | --- |
| `project.seed` | `20261026` | `7` |
| Experiment folder / tag | `20261221-192826_pilot_v3` | `20261223-230739_pilot_v3_seed7` |
| `checkpoint` | `.../20261221-143224_source_cov_s20261026/checkpoint_u1000.pth` | `.../20261223-224427_source_cov_seed7_s7/checkpoint_u500.pth` |
| `fingerprint` | `f6090531115731b8dfe5d17180f45f57a4a1fdca40c26539a1a38474af9a00b1` | `a7ba55d0efd595c895857399cf86561874d71a1d15e9208c29b5a423b47ab328` |
| All other experiment / branch fields | Identical | Identical (`budget_fraction=0.2`, `adaptation_updates=500`, `error_training_roles=["source_calib", "source_assess"]`, `threshold_search=[0.05, 0.99, step 0.01]`, `bootstrap_samples=1000`) |

Note: `midogcx/models/error_predictor.py:161` hardcodes `random_state=0` for `HistGradientBoostingRegressor`, so both predictors fit with `random_state=0` in both seeds. `selection.json` in `source_cov_seed7` records `config_fingerprint = f6090531115731b8dfe5d17180f45f57a4a1fdca40c26539a1a38474af9a00b1` (base config hash).

---

## 2. Source Baseline Selection (`selection/selection.csv`, `selection/selection.json`)

- **Roles scored**: `threshold_and_calibration: source_calib`, `selection: source_assess`
- **`target_roles_used`**: `[]`
- **Criterion**: highest pooled F1 on `source_assess` at the threshold locked on `source_calib`; among candidates within `0.01` pooled F1 of the best (`near_best_updates: [500, 1000, 1250]`), fewest updates wins.
- **Selected update**: **`u500`** (`checkpoint_u500.pth`), threshold **`0.81`**.
- **Gate (`source_assess_f1 >= 0.226`, `source_calib_f1 >= 0.366`, `source_assess_raw_detections >= 1000`)**: **PASS** (all 6 candidates pass all 3 criteria).

| Update | Thr | Calib F1 | Calib Prec / Rec | Calib AP | Calib Raw | Assess F1 | Assess Prec / Rec | TP / FP / FN | Assess MAE / Bias | Assess AP | Assess Raw | Gate |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | :---: |
| `250` | 0.66 | 0.4444 | 0.4762 / 0.4167 | 0.3512 | 141,943 | 0.3864 | 0.5484 / 0.2982 | 17 / 14 / 40 | 3.25 / -3.25 | 0.3837 | 225,823 | PASS |
| **`500` (sel)** | **0.81** | **0.5490** | **0.5185 / 0.5833** | **0.4407** | **55,360** | **0.4898** | **0.5854 / 0.4211** | **24 / 17 / 33** | **2.00 / -2.00** | **0.4922** | **84,288** | **PASS** |
| `750` | 0.60 | 0.5091 | 0.4516 / 0.5833 | 0.3403 | 56,096 | 0.4742 | 0.5750 / 0.4035 | 23 / 17 / 34 | 2.625 / -2.125 | 0.5043 | 81,931 | PASS |
| `1000` | 0.73 | 0.5385 | 0.5000 / 0.5833 | 0.4283 | 21,706 | 0.4800 | 0.5581 / 0.4211 | 24 / 19 / 33 | 2.50 / -1.75 | 0.5285 | 29,895 | PASS |
| `1250` | 0.73 | 0.5417 | 0.5417 / 0.5417 | 0.4049 | 18,674 | 0.4889 | 0.6667 / 0.3860 | 22 / 11 / 35 | 3.00 / -3.00 | 0.5428 | 24,704 | PASS |
| `1500` | 0.82 | 0.5532 | 0.5652 / 0.5417 | 0.4089 | 15,841 | 0.4598 | 0.6667 / 0.3509 | 20 / 10 / 37 | 3.375 / -3.375 | 0.5342 | 21,328 | PASS |

---

## 3. Gate Outcome
Passed all three criteria at `u500` (`assess_F1 = 0.4898`, `calib_F1 = 0.5490`, `raw_dets = 84,288`). Proceeded to `pilot_v3_seed7`.

---

## 4. Pilot Results on `target_assess` (`comparison.csv`, `threshold.json`, `metrics/*.json`)

- **Locked threshold** (`threshold.json`, pooled F1 on `source_calib` over `[0.05, 0.99]` step `0.01`): **`0.81`** (applied to every method in `metrics/*.json`; `nms_radius_px = 25.0`, `match_radius_um = 7.5`).
- **Evaluation set**: 10 `target_assess` specimens, 162 ground-truth mitotic figures.
- **AP (`target_assess`, descriptive)**: **not available** — `metrics/source_only_predictions.json` is 17.5 MB, exceeding the 10 MB Google Drive MCP download limit, and the ground-truth matcher was not executed on VM without complete predictions for all 6 methods.

| Method | Precision | Recall | F1 | TP / FP / FN | AP | MAE | Signed Bias | MAE 95% CI | Raw Dets (`>=0.01`) |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | ---: |
| `learned_loss` | 0.577 | 0.370 | 0.451 | 60 / 44 / 102 | not available | 5.8 | -5.8 | [3.30, 8.30] | 5,373 |
| `density` | 0.516 | 0.296 | 0.376 | 48 / 45 / 114 | not available | 6.9 | -6.9 | [3.40, 10.70] | 11,260 |
| `random` | 0.619 | 0.241 | 0.347 | 39 / 24 / 123 | not available | 9.9 | -9.9 | [5.10, 14.80] | 5,631 |
| `count_error` | 0.783 | 0.222 | 0.346 | 36 / 10 / 126 | not available | 11.6 | -11.6 | [5.70, 18.50] | 2,181 |
| `source_only` | 0.293 | 0.346 | 0.317 | 56 / 135 / 106 | not available | 8.1 | +2.9 | [2.50, 16.90] | not available (>10 MB) |
| `uncertainty` | 0.816 | 0.191 | 0.310 | 31 / 7 / 131 | not available | 12.4 | -12.4 | [6.30, 19.30] | 2,922 |

Raw detection score counts (`metrics/*_predictions.json` for adapted branches):
- `density`: `total=11,260`, `>=0.50: 244`, `>=0.81: 99`, `max=0.9972`, `median=0.0195`
- `random`: `total=5,631`, `>=0.50: 119`, `>=0.81: 69`, `max=0.9998`, `median=0.0161`
- `learned_loss`: `total=5,373`, `>=0.50: 208`, `>=0.81: 114`, `max=1.0000`, `median=0.0160`
- `uncertainty`: `total=2,922`, `>=0.50: 89`, `>=0.81: 40`, `max=1.0000`, `median=0.0184`
- `count_error`: `total=2,181`, `>=0.50: 79`, `>=0.81: 49`, `max=0.9998`, `median=0.0169`

---

## 5. Paired Per-Specimen Differences (`paired_comparisons.json`, `metrics/*.json`)

**Aggregation**: **macro per-specimen mean** across the 10 `target_assess` specimens, with **1,000 paired bootstrap resamples** (`seed = 20261026`), matching `pilot_v3` (`docs/PILOT_V3_DIAGNOSIS.md`).

### 5a. Stored comparisons vs `source_only` (`paired_comparisons.json`)
| Comparison | Mean Δ F1 [95% CI] | Mean Δ Abs Count Error (MAE) [95% CI] | Mean Δ Signed Bias [95% CI] |
| --- | --- | --- | --- |
| `random_vs_source_only` | +0.0216 [-0.1572, +0.1776] | +1.80 [-4.00, +7.10] | -12.80 [-26.70, -4.20] |
| `uncertainty_vs_source_only` | -0.0369 [-0.1369, +0.0711] | +4.30 [+0.40, +8.20] | -15.30 [-32.40, -4.90] |
| `density_vs_source_only` | +0.0803 [-0.0304, +0.1988] | -1.20 [-7.30, +3.40] | -9.80 [-23.30, -1.80] |
| `learned_loss_vs_source_only` | +0.1366 [-0.0186, +0.2789] | -2.30 [-11.20, +3.50] | -8.70 [-20.10, -1.10] |
| `count_error_vs_source_only` | -0.0149 [-0.1343, +0.0866] | +3.50 [0.00, +7.30] | -14.50 [-31.50, -4.20] |

### 5b. Recall deltas vs `source_only` and all comparisons vs `random` (`metrics/*.json`, 1,000 bootstrap, seed `20261026`)
| Comparison | Mean Δ Recall [95% CI] | Mean Δ F1 [95% CI] | Mean Δ MAE [95% CI] | Mean Δ Bias [95% CI] |
| --- | --- | --- | --- | --- |
| `random_vs_source_only` | -0.0546 [-0.2010, +0.1000] | +0.0216 [-0.1362, +0.1871] | +1.80 [-4.80, +6.90] | -12.80 [-26.70, -4.20] |
| `uncertainty_vs_source_only` | -0.1039 [-0.2174, +0.0039] | -0.0369 [-0.1417, +0.0676] | +4.30 [+0.10, +8.50] | -15.30 [-32.40, -4.90] |
| `density_vs_source_only` | +0.0038 [-0.0988, +0.1179] | +0.0803 [-0.0204, +0.2035] | -1.20 [-7.60, +3.30] | -9.80 [-23.20, -1.80] |
| `learned_loss_vs_source_only` | +0.0648 [-0.0996, +0.1996] | +0.1366 [-0.0287, +0.2791] | -2.30 [-11.50, +3.70] | -8.70 [-19.90, -1.20] |
| `count_error_vs_source_only` | -0.0950 [-0.2057, +0.0121] | -0.0149 [-0.1230, +0.0839] | +3.50 [-0.20, +7.40] | -14.50 [-31.51, -4.30] |
| `uncertainty_vs_random` | -0.0493 [-0.1940, +0.1192] | -0.0586 [-0.2401, +0.1572] | +2.50 [-0.20, +5.60] | -2.50 [-5.60, +0.20] |
| `density_vs_random` | +0.0585 [-0.0515, +0.1749] | +0.0587 [-0.0592, +0.2032] | -3.00 [-5.30, -0.80] | +3.00 [+0.80, +5.30] |
| `learned_loss_vs_random` | +0.1194 [-0.0203, +0.2989] | +0.1150 [-0.0266, +0.3118] | -4.10 [-8.20, -0.60] | +4.10 [+0.60, +8.20] |
| `count_error_vs_random` | -0.0404 [-0.1392, +0.0605] | -0.0365 [-0.1836, +0.0962] | +1.70 [-1.00, +4.90] | -1.70 [-4.91, +1.00] |

---

## 6. Selection Audit (`selections/*.json`)

Total `target_pool` budget (`20%` of candidate area): **`0.724015 mm²`**.

| Strategy | Regions | Specimens (of 12) | Used Area (mm²) | Util. | Positive Boxes | Positive Regions | Dominant Specimen | Positives by Specimen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `random` | 98 | 12 | 0.723773 | 0.9997 | 15 | 15 | `550` (22) | `{506: 4, 529: 2, 550: 9}` |
| `uncertainty` | 80 | 7 | 0.723905 | 0.9998 | 7 | 7 | `505` (54) | `{505: 1, 529: 1, 550: 5}` |
| `density` | 80 | 7 | 0.723952 | 0.9999 | 14 | 14 | `505` (54) | `{505: 1, 529: 2, 550: 10, 551: 1}` |
| `learned_loss` | 92 | 9 | 0.723796 | 0.9997 | 21 | 20 | `550` (31) | `{506: 2, 529: 2, 550: 17}` |
| `count_error` | 96 | 11 | 0.723690 | 0.9995 | 27 | 26 | `550` (36) | `{506: 3, 529: 1, 550: 22, 551: 1}` |

### Pairwise Jaccard Overlap of Selected Region IDs
| Pair | Intersection | Union | Jaccard |
| --- | ---: | ---: | ---: |
| `uncertainty` vs `density` | 67 | 93 | **0.7204** |
| `learned_loss` vs `count_error` | 51 | 137 | **0.3723** |
| `random` vs `count_error` | 30 | 164 | 0.1829 |
| `random` vs `learned_loss` | 26 | 164 | 0.1585 |
| `density` vs `count_error` | 24 | 152 | 0.1579 |
| `density` vs `learned_loss` | 20 | 152 | 0.1316 |
| `uncertainty` vs `count_error` | 19 | 157 | 0.1210 |
| `random` vs `density` | 17 | 161 | 0.1056 |
| `uncertainty` vs `learned_loss` | 16 | 156 | 0.1026 |
| `random` vs `uncertainty` | 15 | 163 | 0.0920 |

---

## 7. Predictors (`predictor_report.json`)

Fitted on **687** regions across **12** source specimens (`source_calib` + `source_assess`, 5-fold `GroupKFold`, no `target_pool` labels).

| Predictor | Non-zero / Total | `fraction_zero` | All-zero MAE (`= mean`) | OOF MAE | OOF Spearman | In-sample MAE | In-sample Spearman |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `count_error` (`abs_count_error`) | **22 / 687** | 0.967977 | **0.033479** | **0.062594** | **0.110621** | 0.044806 | 0.298795 |
| `learned_loss` (`detector_loss`) | not reported | not reported | not applicable | **3.149543** | **0.317368** | 2.391775 | 0.503561 |

---

## 8. Side-by-Side: Seed `20261026` vs Seed `7` (No Pooling / No Averaging)

Sources: `docs/PILOT_V3_DIAGNOSIS.md` (seed `20261026`) and `20261223-230739_pilot_v3_seed7` (seed `7`).

### 8a. Pilot metrics on `target_assess`
- Seed `20261026`: baseline `u1000`, locked threshold **`0.80`**.
- Seed `7`: baseline `u500`, locked threshold **`0.81`**.

| Method | F1 (`s20261026`) | F1 (`s7`) | Recall (`s20261026`) | Recall (`s7`) | Precision (`s20261026`) | Precision (`s7`) | MAE (`s20261026`) | MAE (`s7`) | Bias (`s20261026`) | Bias (`s7`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `source_only` | 0.439 | 0.317 | 0.377 | 0.346 | 0.526 | 0.293 | 6.4 | 8.1 | -4.6 | +2.9 |
| `uncertainty` | 0.475 | 0.310 | 0.352 | 0.191 | 0.731 | 0.816 | 8.4 | 12.4 | -8.4 | -12.4 |
| `count_error` | 0.454 | 0.346 | 0.321 | 0.222 | 0.776 | 0.783 | 9.5 | 11.6 | -9.5 | -11.6 |
| `density` | 0.452 | 0.376 | 0.302 | 0.296 | 0.891 | 0.516 | 10.7 | 6.9 | -10.7 | -6.9 |
| `learned_loss` | 0.374 | 0.451 | 0.247 | 0.370 | 0.769 | 0.577 | 11.0 | 5.8 | -11.0 | -5.8 |
| `random` | 0.364 | 0.347 | 0.241 | 0.241 | 0.750 | 0.619 | 11.0 | 9.9 | -11.0 | -9.9 |

### 8b. Selection counts & overlap
| Strategy | Regions (`s20261026` / `s7`) | Specimens (`s20261026` / `s7`) | Pos. Boxes (`s20261026` / `s7`) | Dominant Slide (`s20261026` / `s7`) |
| --- | --- | --- | --- | --- |
| `random` | 99 / 98 | 12 / 12 | 6 / 15 | 550 (17) / 550 (22) |
| `uncertainty` | 80 / 80 | 7 / 7 | 9 / 7 | 505 (54) / 505 (54) |
| `density` | 82 / 80 | 7 / 7 | 19 / 14 | 505 (54) / 505 (54) |
| `learned_loss` | 95 / 92 | 10 / 9 | 27 / 21 | 550 (36) / 550 (31) |
| `count_error` | 89 / 96 | 9 / 11 | 24 / 27 | 550 (38) / 550 (36) |

Key Jaccard overlaps:
- `uncertainty` vs `density`: `0.7609` (`s20261026`) / `0.7204` (`s7`)
- `learned_loss` vs `count_error`: `0.4264` (`s20261026`) / `0.3723` (`s7`)

### What repeats vs what does not
**Repeats in both seeds:**
- All five adapted branches produce strongly negative signed bias relative to `source_only` (`ΔBias` 95% CI strictly below zero in both seeds).
- All five adapted branches have higher pooled precision than `source_only`.
- Two selection clusters repeat with nearly identical dominance: `uncertainty` + `density` (Jaccard `0.72–0.76`, both putting **54/80–82** regions on slide `505`), and `count_error` + `learned_loss` (Jaccard `0.37–0.43`, both concentrating **31–38** regions on slide `550` and capturing 2–4× more positive boxes than `uncertainty`).
- `count_error` predictor target is extremely sparse (`23/687` vs `22/687` non-zero) with OOF MAE worse than constant-zero (`0.0504` and `0.0626` vs `0.0335`).
- In both seeds, **no** strategy has a paired Δ F1 95% CI vs `source_only` excluding zero.

**Does NOT repeat across seeds:**
- **Method ranking on F1 and MAE reverses completely**: `uncertainty` is #1 in seed `20261026` (`F1 0.475`, `MAE 8.4`) but #6 in seed `7` (`F1 0.310`, `MAE 12.4`); `learned_loss` is #5 among adapted in seed `20261026` (`F1 0.374`, `MAE 11.0`) but #1 in seed `7` (`F1 0.451`, `MAE 5.8`).
- **`MAE` vs `source_only`**: all five adapted branches worsened MAE in seed `20261026` (`+2.0` to `+4.6`), whereas in seed `7` `learned_loss` (`-2.3`) and `density` (`-1.2`) improved MAE relative to `source_only` (`8.1`).
- **`source_only` bias sign**: negative (`-4.6`) in seed `20261026` vs positive (`+2.9`, driven by slide `527` having `89` predictions vs `43` GT) in seed `7`.
- **Selected source update**: `u1000` in seed `20261026` vs `u500` in seed `7`.

---

## 9. Errors, Resumes, and Interrupted Stages

Artifacts: `20261223-224427_source_cov_seed7_s7/train.log`, Drive timestamps under `20261223-230739_pilot_v3_seed7/branches/`.

- **`20261223-224427_source_cov_seed7_s7`**: completed in a single uninterrupted pass (`u1` → `u1500`, `731.2s`). Zero errors, zero resumes.
- **`20261223-230739_pilot_v3_seed7`**:
  - **First session (`2026-12-23T23:07:39Z` – `2026-12-24T00:04:19Z`)**: completed `threshold.json`, both predictors + `predictor_report.json`, `ranking_overlap.json`, `selections/`, `metrics/source_only*`, `branches/random` (`1434.6s`), and `branches/uncertainty` (`1413.0s`). **Interrupted** immediately after creating `branches/density/` at `2026-12-24T00:04:19Z` (no `density/train_summary.json` or `density/checkpoint.pth` from that session).
  - **Resumed session (`2026-12-27`, via `--resume`)**: reused `source_cov_seed7` (`u500`), `source_only`, `random`, and `uncertainty`; re-ran `branches/density` (`05:12:48Z` → `05:35:17Z`, `1348.0s`), `branches/learned_loss` (`05:36:50Z` → `05:59:56Z`, `1385.0s`), and `branches/count_error` (`06:01:24Z` → `06:24:25Z`, `1379.6s`); wrote `comparison.csv` and `paired_comparisons.json` at `06:25:52Z`.
