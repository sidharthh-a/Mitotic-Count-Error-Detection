# `pilot_v3` Read-Only Diagnosis

- **Experiment folder (Drive)**: `outputs/experiments/20261221-192826_pilot_v3` (`1ZbyI9CTrjVhW9MAxcw_m0v0-TvDn7DRn`)
- **Frozen baseline checkpoint**: `outputs/runs/20261221-143224_source_cov_s20261026/checkpoint_u1000.pth`
- **Config fingerprint**: `f6090531115731b8dfe5d17180f45f57a4a1fdca40c26539a1a38474af9a00b1` (`config.json`)
- **Scope**: Strictly read-only diagnostic. No training was run, no code or baseline was modified, and no threshold, setting, or checkpoint is selected using `target_assess`. All `target_assess` AP values below are **descriptive only**.

## 0. Headline Summary (`comparison.csv`)

Evaluated on the 10 `target_assess` specimens (162 ground-truth mitotic figures, `match_radius_um = 7.5`, `nms_radius_px = 25.0`, applied `score_threshold = 0.80` locked on `source_calib`):

| Method | Precision | Recall | F1 | TP / FP / FN | MAE | Mean Signed Bias | MAE 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `source_only` | 0.526 | 0.377 | 0.439 | 61 / 55 / 101 | 6.4 | -4.6 | [3.30, 10.80] |
| `uncertainty` | 0.731 | 0.352 | 0.475 | 57 / 21 / 105 | 8.4 | -8.4 | [3.20, 15.00] |
| `count_error` | 0.776 | 0.321 | 0.454 | 52 / 15 / 110 | 9.5 | -9.5 | [4.30, 15.10] |
| `density` | 0.891 | 0.302 | 0.452 | 49 / 6 / 113 | 10.7 | -10.7 | [4.80, 17.60] |
| `learned_loss` | 0.769 | 0.247 | 0.374 | 40 / 12 / 122 | 11.0 | -11.0 | [5.90, 16.30] |
| `random` | 0.750 | 0.241 | 0.364 | 39 / 13 / 123 | 11.0 | -11.0 | [4.80, 18.80] |

Every adapted branch raises pooled precision (+0.205 to +0.365) while lowering pooled recall (-0.025 to -0.136) and worsening counting MAE (+2.0 to +4.6) relative to `source_only`.

---

## 1. Paired Per-Specimen Comparisons

### 1a. Stored comparisons vs `source_only` (`paired_comparisons.json`, $n = 10$ specimens)

`paired_comparisons.json` stores paired deltas relative to `source_only` for `delta_f1`, `delta_abs_count_error` (MAE change; positive = worse than `source_only`), and `delta_signed_bias` (negative = more under-counting).

| Comparison | Mean Δ F1 [95% CI] | Mean Δ Abs Count Error [95% CI] | Mean Δ Signed Bias [95% CI] |
| --- | --- | --- | --- |
| `random_vs_source_only` | -0.0018 [-0.1606, +0.1750] | +4.60 [+1.10, +8.60] | -6.40 [-9.90, -3.30] |
| `uncertainty_vs_source_only` | +0.1179 [-0.0142, +0.2688] | +2.00 [-0.90, +4.70] | -3.80 [-6.10, -1.40] |
| `density_vs_source_only` | +0.1036 [-0.0510, +0.2775] | +4.30 [+1.00, +7.70] | -6.10 [-9.00, -3.10] |
| `learned_loss_vs_source_only` | -0.0365 [-0.1120, +0.0417] | +4.60 [+1.50, +8.00] | -6.40 [-9.40, -3.50] |
| `count_error_vs_source_only` | +0.0994 [-0.0484, +0.2588] | +3.10 [+0.10, +6.20] | -4.90 [-7.50, -2.10] |

Notes:
- For **all** strategies except `uncertainty`, the 95% CI for Δ MAE is strictly positive (worse counting error than `source_only`).
- For **every** strategy including `uncertainty`, the 95% CI for Δ signed bias is strictly negative (significantly stronger under-counting than `source_only`).
- For **every** strategy, the 95% CI for Δ F1 vs `source_only` spans zero.

### 1b. Paired recall deltas vs `source_only` and all comparisons vs `random`

Computed directly from per-specimen rows in `metrics/*.json` using 1,000 paired bootstrap resamples (seed `20261026`), matching the experiment bootstrap count:

| Comparison | Mean Δ Recall [95% CI] | Mean Δ F1 [95% CI] | Mean Δ MAE [95% CI] |
| --- | --- | --- | --- |
| `random_vs_source_only` | -0.0487 [-0.1666, +0.0702] | -0.0018 [-0.1621, +0.1665] | +4.60 [+1.20, +8.70] |
| `uncertainty_vs_source_only` | +0.0797 [-0.0329, +0.2057] | +0.1179 [-0.0042, +0.2565] | +2.00 [-0.90, +5.10] |
| `density_vs_source_only` | +0.0287 [-0.0896, +0.1600] | +0.1036 [-0.0337, +0.2625] | +4.30 [+0.70, +8.00] |
| `learned_loss_vs_source_only` | -0.0888 [-0.1589, -0.0214] | -0.0365 [-0.1093, +0.0432] | +4.60 [+1.30, +8.00] |
| `count_error_vs_source_only` | +0.0381 [-0.0971, +0.1714] | +0.0994 [-0.0437, +0.2549] | +3.10 [+0.10, +6.50] |
| `uncertainty_vs_random` | +0.1285 [+0.0572, +0.2085] | +0.1197 [+0.0571, +0.1911] | -2.60 [-4.80, -0.50] |
| `density_vs_random` | +0.0775 [+0.0166, +0.1646] | +0.1053 [+0.0313, +0.2066] | -0.30 [-2.00, +1.60] |
| `learned_loss_vs_random` | -0.0400 [-0.1437, +0.0740] | -0.0347 [-0.1754, +0.1056] | +0.00 [-3.70, +3.40] |
| `count_error_vs_random` | +0.0869 [-0.0026, +0.1886] | +0.1012 [-0.0049, +0.2121] | -1.50 [-4.20, +0.90] |

*Note*: The small difference between pooled recall (where every adapted method is below `source_only`) and macro per-specimen Δ recall (positive for `uncertainty`, `density`, `count_error`) comes from low-count specimens where `source_only` had 0 TP and adapted methods gained 1–2 TP, while high-count specimens (e.g., slides 527, 549) dropped sharply in recall.

---

## 2. Selection Audit (`selections/*.json`)

Total `target_pool` budget (`20%` of candidate area): **0.724015 mm²**.

| Strategy | Regions | Specimens (of 12) | Tissue Area (mm²) | Budget Util. | Positive Boxes | Positive Regions | Dominant Specimen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `random` | 99 | 12 | 0.723916 | 0.9999 | 6 | 6 | 550 (17) |
| `uncertainty` | 80 | 7 | 0.724000 | 1.0000 | 9 | 9 | 505 (**54** / 80) |
| `density` | 82 | 7 | 0.723992 | 1.0000 | 19 | 18 | 505 (**54** / 82) |
| `learned_loss` | 95 | 10 | 0.723638 | 0.9995 | 27 | 26 | 550 (36 / 95) |
| `count_error` | 89 | 9 | 0.723652 | 0.9995 | 24 | 23 | 550 (38 / 89) |

Per-specimen region counts:
- `random`: `{505: 13, 506: 11, 509: 4, 511: 10, 513: 4, 525: 12, 529: 13, 530: 9, 543: 3, 550: 17, 551: 2, 553: 1}`
- `uncertainty`: `{505: 54, 506: 8, 511: 4, 529: 1, 543: 1, 550: 10, 551: 2}`
- `density`: `{505: 54, 506: 4, 511: 3, 529: 3, 543: 1, 550: 16, 551: 1}`
- `learned_loss`: `{505: 3, 506: 13, 509: 2, 511: 16, 525: 4, 529: 11, 530: 2, 543: 4, 550: 36, 551: 4}`
- `count_error`: `{505: 4, 506: 13, 509: 2, 511: 17, 529: 7, 530: 1, 543: 6, 550: 38, 551: 1}`

### Pairwise Jaccard Overlap of Selected Region IDs

| Pair | Intersection | Union | Jaccard |
| --- | ---: | ---: | ---: |
| `density` vs `uncertainty` | 70 | 92 | **0.7609** |
| `count_error` vs `learned_loss` | 55 | 129 | **0.4264** |
| `density` vs `learned_loss` | 29 | 148 | 0.1959 |
| `count_error` vs `density` | 27 | 144 | 0.1875 |
| `count_error` vs `uncertainty` | 23 | 146 | 0.1575 |
| `uncertainty` vs `learned_loss` | 23 | 152 | 0.1513 |
| `uncertainty` vs `random` | 16 | 163 | 0.0982 |
| `density` vs `random` | 16 | 165 | 0.0970 |
| `learned_loss` vs `random` | 12 | 182 | 0.0659 |
| `count_error` vs `random` | 10 | 178 | 0.0562 |

Two distinct selection clusters emerge:
1. `uncertainty` and `density` overlap heavily (`0.7609`) and both concentrate 54 of ~80 regions on a single slide (`505`).
2. `count_error` and `learned_loss` overlap moderately (`0.4264`) and both concentrate ~36–38 regions on slide `550`, while capturing roughly 2.5–3× as many positive regions as `uncertainty` and 4× as many as `random`.

---

## 3. `target_pool` Coverage (`data/metadata/MIDOG++.json` + `data/splits/regions.csv`)

- `target_pool` slides (12): `[505, 506, 509, 511, 513, 525, 529, 530, 543, 550, 551, 553]`
- Total `target_pool` mitotic figures (`category_id = 1`, excluding `not mitotic figure`): **161**
- Total `target_pool` candidate grid regions (`tissue >= 0.5`): **468** (total area **3.620077 mm²**)
- Mitotic centers inside **any** candidate grid region: **38 / 161 (23.6%)** across **37** positive regions
- Mitotic centers **excluded** by the `tissue >= 0.5` grid rule before any acquisition starts: **123 / 161 (76.4%)**
  - Excluded per slide: `{505: 1, 506: 7, 509: 18, 511: 1, 513: 1, 525: 10, 529: 17, 530: 6, 543: 3, 550: 13, 551: 24, 553: 22}`

Remaining after the 20% budget (`selections/*.json`):

| Strategy | Mitoses Selected / 161 | % of All `target_pool` | % of Grid-Covered (38) | Positive Regions / 37 |
| --- | ---: | ---: | ---: | ---: |
| `random` | 6 / 161 | 3.7% | 15.8% | 6 / 37 |
| `uncertainty` | 9 / 161 | 5.6% | 23.7% | 9 / 37 |
| `density` | 19 / 161 | 11.8% | 50.0% | 18 / 37 |
| `count_error` | 24 / 161 | 14.9% | 63.2% | 23 / 37 |
| `learned_loss` | 27 / 161 | 16.8% | 71.1% | 26 / 37 |

---

## 4. Adaptation Logs & Raw Detection Counts (`branches/*/train_summary.json`, `metrics/*_predictions.json`)

Shared adaptation hyperparameters across all 5 branches (`config.json` and `train_summary.json`):
- `updates = 500`, `batch_size = 2`, `lr_head = 5e-4`, `lr_backbone = 5e-5`, `warmup_updates = 50`, `weight_decay = 1e-4`, `grad_clip = 10.0`, `fraction_positive = 0.5`, `replay_probability = 0.0` (`n_source_replay_regions = 0`), `positive_crops = false`.
- Schedule: linear warmup to `lr_head = 5e-4` at update 50, then cosine decay to `0` at update 500.
- *Note*: Losses are logged every 20 updates, so update **250** is bracketed by updates **240** and **260**.

| Branch | Target Reg. / Pos. Items | u=20 `cls` / `box` | u=100 `cls` / `box` | u=240 `cls` / `box` | u=260 `cls` / `box` | u=500 `cls` / `box` | First `cls < 0.01` | First `cls < 0.001` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random` | 99 / 6 | 10.3413 / 0.0000 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0001 / 0.0132 | 0.0001 / 0.0040 | u=60 | u=100 |
| `uncertainty` | 80 / 9 | 0.0005 / 0.0000 | 0.0000 / 0.0000 | 0.0010 / 0.0000 | 0.0001 / 0.0193 | 0.0000 / 0.0055 | u=20 | u=20 |
| `density` | 82 / 18 | 0.0182 / 0.0000 | 0.0001 / 0.0000 | 0.0005 / 0.0198 | 0.0004 / 0.0326 | 0.0001 / 0.0133 | u=100 | u=100 |
| `learned_loss` | 95 / 26 | 4.9171 / 0.0000 | 0.0053 / 0.0000 | 0.0023 / 0.0330 | 0.0012 / 0.0159 | 0.0001 / 0.0135 | u=100 | u=140 |
| `count_error` | 89 / 23 | 2.4312 / 0.0000 | 0.0023 / 0.0000 | 0.0095 / 0.0946 | 0.0043 / 0.0683 | 0.0001 / 0.0083 | u=100 | u=280 |

Every branch collapses classification loss below `0.01` by update 100 (and `uncertainty` by update 20). With `fraction_positive = 0.5`, `batch_size = 2`, and 6–26 positive items, each positive region is revisited roughly **20–83 times** during the 500 updates with zero source replay and no jittered positive crops.

### Raw Detection Counts & Score Shift on `target_assess` (`score_floor = 0.01`)

| Method | Total Raw Dets (10 slides) | vs `source_only` | `score >= 0.50` | `score >= 0.80` | Max Score | Median Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `source_only` | **38,208** | — | 436 | 121 | 0.9792 | 0.0163 |
| `learned_loss` | 2,878 | -92.5% | 120 | 60 | 0.9999 | 0.0170 |
| `count_error` | 2,030 | -94.7% | 99 | 70 | 0.9998 | 0.0148 |
| `random` | 1,332 | -96.5% | 87 | 54 | 0.9982 | 0.0191 |
| `uncertainty` | 1,215 | -96.8% | 116 | 83 | 0.9997 | 0.0240 |
| `density` | 1,103 | -97.1% | 86 | 60 | 0.9999 | 0.0210 |

Per-slide raw detections:
- `source_only`: `{515: 3146, 518: 2172, 521: 603, 523: 3413, 524: 3128, 527: 12010, 532: 2776, 536: 964, 546: 5985, 549: 4011}`
- `random`: `{515: 90, 518: 46, 521: 3, 523: 204, 524: 136, 527: 272, 532: 45, 536: 35, 546: 384, 549: 117}`
- `uncertainty`: `{515: 70, 518: 38, 521: 21, 523: 167, 524: 74, 527: 393, 532: 52, 536: 41, 546: 198, 549: 161}`
- `density`: `{515: 67, 518: 49, 521: 4, 523: 168, 524: 61, 527: 330, 532: 54, 536: 32, 546: 221, 549: 117}`
- `learned_loss`: `{515: 181, 518: 67, 521: 27, 523: 164, 524: 153, 527: 1593, 532: 144, 536: 50, 546: 269, 549: 230}`
- `count_error`: `{515: 101, 518: 144, 521: 47, 523: 307, 524: 164, 527: 489, 532: 98, 536: 199, 546: 373, 549: 108}`

---

## 5. Threshold Verification & Descriptive Threshold-Free AP

### Applied threshold (`threshold.json` and `metrics/*.json`)
- `threshold.json`: `best_threshold = 0.8` (`search_range = [0.05, 0.99]`, criterion: pooled F1 on `source_calib` specimens `[16, 63, 99, 101, 103]`).
- Every method's `metrics/*.json` confirms `score_threshold = 0.8`, `nms_radius_px = 25.0`, `match_radius_um = 7.5`.

### Threshold-free AP on `target_assess` (**descriptive only — do not use to choose settings**)

Computed via `midogcx.evaluation.evaluate.average_precision_specimens` on `metrics/*_predictions.json` against the 162 `target_assess` mitotic figures:

| Method | Descriptive AP | Raw Detections (`score >= 0.01`) |
| --- | ---: | ---: |
| `density` | **0.4991** | 1,103 |
| `count_error` | **0.4851** | 2,030 |
| `uncertainty` | 0.4264 | 1,215 |
| `learned_loss` | 0.4085 | 2,878 |
| `source_only` | 0.3739 | 38,208 |
| `random` | 0.3383 | 1,332 |

---

## 6. Count-Error Predictor Diagnostics (`predictor_report.json`)

Trained on **687** regions across **12** source specimens (`source_calib` + `source_assess`, 5-fold group split):
- Non-zero `abs_count_error` training regions: **23 / 687** (`fraction_zero = 0.966521`, **664 zeros**).
- Note: `regions.csv` has 25 positive regions among those 687, meaning only 23 of them produced a non-zero count error under out-of-sample source predictions.
- **MAE of predicting 0 for all regions** (= `mean(abs_count_error)` since the target is non-negative): **0.033479**.
- **Predictor OOF MAE**: **0.050362** (**1.504× worse** than always predicting 0).
- **Predictor OOF Spearman**: **0.234247** (in-sample MAE `0.035238`, in-sample Spearman `0.309174`).
- By comparison, `learned_loss_target` has OOF MAE `1.833253` and OOF Spearman `0.398721` (in-sample Spearman `0.464351`).

### Top-20% capture of non-zero training regions (limitation)
The per-region feature/target/OOF-score table for the 687 `source_calib + source_assess` training regions is **not saved** in `pilot_v3`:
- `predictor_count_error.pkl` and `predictor_learned_loss.pkl` contain only `['feature_names', 'params', 'model', 'target_name', 'fit_report']`.
- `ranking_overlap.json` stores `target_pool` overlap and budget admissions only.
- `calibration_predictions.json` stores predictions for the 5 `source_calib` slides only, not the 7 `source_assess` slides.

Therefore, the exact fraction of the 23 non-zero training regions falling in the top 20% of the `count_error`, `learned_loss`, and `density` rankings **cannot be computed read-only** from the saved `pilot_v3` artifacts. As a proxy on `target_pool` (from `selections/*.json`, 37 positive regions / 38 mitoses inside the grid), the 20% budget captured `learned_loss`: **26/37 (70.3%)**, `count_error`: **23/37 (62.2%)**, `density`: **18/37 (48.6%)**, `uncertainty`: **9/37 (24.3%)**, and `random`: **6/37 (16.2%)**.

---

## Interpretation

**What the data support:**
1. **Severe under-counting is caused by aggressive adaptation suppression, not bad ranking.** All five adapted branches cut raw detections at `score >= 0.01` by **92.5–97.1%** (38,208 → 1,103–2,878) and drive classification loss near zero by update 100 (`u=20` for `uncertainty`). That collapses recall and pushes counting bias from `-4.6` to `-8.4..-11.0`, even though descriptive AP **rises** strongly for `density` (`0.4991`) and `count_error` (`0.4851`) vs `source_only` (`0.3739`).
2. **The candidate grid drops three-quarters of `target_pool` mitoses before acquisition begins.** Only **38 / 161 (23.6%)** mitotic figures lie inside `tissue >= 0.5` grid tiles.
3. **The `count_error` predictor target is too sparse at threshold 0.80.** With only 23 / 687 non-zero regions (96.7% zeros), its OOF MAE (`0.0504`) is worse than a constant-zero baseline (`0.0335`).
4. **High inter-strategy concentration exists.** `uncertainty` and `density` share Jaccard `0.7609` and put 54 of ~80 regions on slide `505`; `count_error` and `learned_loss` share Jaccard `0.4264` and concentrate ~36–38 regions on slide `550`.

**What the data do *not* support:**
1. Claiming that `count_error` beats `uncertainty`, `density`, or `source_only` on F1 or MAE: paired 95% CIs on `target_assess` cross zero for Δ F1 vs `source_only` and vs `random`.
2. Treating descriptive AP differences on `target_assess` as a confirmed win for any strategy—there is only one seed and no adaptation-hyperparameter control yet.

---

## Candidate Next Steps (with decision-boundary audit)

| Option | Evidence in `pilot_v3` | Can it be decided **without** `target_assess`? |
| --- | --- | --- |
| **1. Stabilize adaptation (lower LR, fewer updates, and/or source replay)** | Every branch hits `cls < 0.01` by `u=100` (with 6–26 positive items repeated 20–83×, `replay = 0`, `lr_head = 5e-4`) and collapses raw detections by 92–97%. | **Yes** — check adaptation loss stability and raw-detection preservation on `source_calib` / `target_pool` cross-validation (or held-out source specimens), never on `target_assess`. |
| **2. Replace or relax the `tissue >= 0.5` candidate pool** | 123 / 161 (76.4%) `target_pool` mitoses lie outside the candidate grid before selection even starts; all strategies are capped at ≤ 38 positives. | **Yes** — decided purely from `target_pool` geometry and annotation coverage (plus compute budget). |
| **3. Address `count_error` target sparsity (e.g., dense/continuous count-error target or lower score threshold for defining training error)** | 96.65% zeros (23 / 687 non-zero); OOF MAE `0.0504` vs all-zero `0.0335`. | **Yes** — decided purely on `source_calib + source_assess` predictor OOF metrics (MAE vs zero baseline, Spearman, top-20% capture). |
| **4. Re-run `pilot_v3` diagnostics with source-side OOF table saved** | Exact top-20% capture on the 687 training regions is not currently persisted in `pilot_v3`. | **Yes** — touches only `source_calib + source_assess`. |
| **5. Report `pilot_v3` results as they are** | Complete, uncontaminated run with locked `0.80` threshold, paired CIs, clear negative finding on MAE/recall under current adaptation settings, and descriptive AP showing ranking gain vs calibration collapse. | **Yes** — no further tuning or peeking at `target_assess` required. |

Waiting for your decision before modifying any code, configuration, or starting any new run.

---

## Addendum (Read-Only Follow-Up Checks)

### 1. Specimens and split behind the 687 predictor regions (`cohort_v1.json`, `data/splits/regions.csv`, `scripts/run_acquisition_experiment.py`)

`config.json` sets `error_training_roles = ["source_calib", "source_assess"]`. In `cohort_v1.json`, those two roles contain **13** slides total (5 `source_calib` + 8 `source_assess`). In `data/splits/regions.csv`, slide `101` (`source_calib`) has **0** candidate regions passing `tissue >= 0.5`, leaving **12** specimens and **687** regions:

| Role | `cohort_v1.json` slides | Slides in `regions.csv` (count) | Regions per slide | Total regions | Positive regions (in `regions.csv`) |
| --- | --- | --- | --- | ---: | ---: |
| `source_calib` | `[16, 63, 99, 101, 103]` | `[16, 63, 99, 103]` (**4**) | `{16: 26, 63: 87, 99: 118, 103: 1}` | **232** | **7** (`{16: 2, 63: 3, 99: 2}`) |
| `source_assess` | `[11, 25, 43, 67, 91, 114, 119, 135]` | `[11, 25, 43, 67, 91, 114, 119, 135]` (**8**) | `{11: 59, 25: 57, 43: 78, 67: 88, 91: 78, 114: 78, 119: 9, 135: 8}` | **455** | **18** (`{11: 3, 43: 3, 67: 3, 114: 9}`) |
| **Total** | **13** slides | **12** slides | — | **687** | **25** |

*Correction note on Section 6 above*: `source_assess` has **8** slides (not 7); `source_calib` has **5** slides in `cohort_v1.json` (4 with regions in `regions.csv`).

**Were any `target_pool` labels used to fit either predictor?**
**No.** `scripts/run_acquisition_experiment.py` (lines 232–261) restricts `err_regions` strictly to `error_training_roles` (`["source_calib", "source_assess"]`). Neither `target_pool` nor `target_assess` regions or labels enter `fit_predictors(...)` for either `predictor_count_error.pkl` or `predictor_learned_loss.pkl`.

### 2. How paired F1, recall, and AP are aggregated

- **Paired F1 (and MAE / signed bias) in `paired_comparisons.json`** (`midogcx/evaluation/metrics.py:156–201`): **per specimen** (macro mean of per-specimen differences `a.f1 - b.f1`, `a.abs_count_error - b.abs_count_error`, and `a.signed_bias - b.signed_bias` across the 10 `target_assess` specimens, with specimen-level bootstrap 95% CIs).
- **Paired recall deltas in Section 1b above**: also **per specimen** (macro mean of per-specimen `recall_a - recall_b`, 1,000 paired specimen bootstrap resamples, seed `20261026`).
- **Headline F1 / Precision / Recall in `comparison.csv`**: **pooled** micro-aggregates (`tp`, `fp`, `fn` summed across the 10 specimens before dividing).
- **Descriptive threshold-free AP (`average_precision_specimens` in `midogcx/evaluation/evaluate.py:92–160`)**: **pooled** across all listed specimens. After per-specimen NMS (`nms_radius_px = 25.0`, no score threshold), all detections from all 10 specimens are concatenated, sorted globally by score descending, matched per specimen within `match_radius_um = 7.5`, and integrated against total pooled `n_gt = 162`.

### 3. Does `regions.csv` contain cells with `tissue < 0.5`?

**No — they were never written.** Across all **2,395** rows of `data/splits/regions.csv` (`source_train`: 745, `source_calib`: 232, `source_assess`: 455, `target_pool`: 468, `target_assess`: 495):
- Minimum `tissue_px / (width * height)` is **`0.500000`**; maximum is `1.000000`.
- Count with fraction `< 0.5`: **`0`**.
- Filter location: `midogcx/data/patches.py:76` (`if frac < min_tissue_fraction: continue`, default `min_tissue_fraction = 0.5`).

**What including them would require:**
1. Lowering `dataset.min_tissue_fraction` in config (and/or passing a lower threshold to the region-grid builder) and **regenerating `data/splits/regions.csv`** from the slide images and tissue masks (it cannot be done from the existing CSV alone because skipped cells are absent).
2. Recomputing the `20%` `target_pool` budget area (which scales linearly with total candidate tissue area), re-fitting the predictors on the expanded `source_calib + source_assess` grid, and re-running selection and adaptation.

### 4. Branch scores and AP on saved `source_calib` / `source_assess` predictions

**Not available in `pilot_v3` outputs.**
- `pilot_v3` saves `calibration_predictions.json` only once — for the frozen **`source_only`** detector on `source_calib` (`[16, 63, 99, 101, 103]`).
- None of the five adapted branch folders (`branches/{random,uncertainty,density,learned_loss,count_error}/`) contain `source_calib` or `source_assess` predictions (each holds only `train.log`, `train_summary.json`, and `checkpoint.pth`), and `metrics/` contains `target_assess` predictions only.
- Comparing adapted branch scores and AP against `source_only` on `source_calib` / `source_assess` would require running inference with each branch’s saved `checkpoint.pth` on the source slides (not done here, read-only rule).

### 5. Selected `target_pool` mitoses by specimen (`selections/*.json`)

Positive counts (`n_positives`) inside each method's selected 20%-budget regions across all 12 `target_pool` slides:

| Slide ID | Grid-Covered Positives (of 38) | `random` | `uncertainty` | `density` | `learned_loss` | `count_error` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 505 | 1 | 0 | 1 | 1 | 0 | 1 |
| 506 | 5 | 2 | 0 | 0 | 1 | 0 |
| 509 | 0 | 0 | 0 | 0 | 0 | 0 |
| 511 | 0 | 0 | 0 | 0 | 0 | 0 |
| 513 | 0 | 0 | 0 | 0 | 0 | 0 |
| 525 | 0 | 0 | 0 | 0 | 0 | 0 |
| 529 | 3 | 0 | 0 | 2 | 2 | 2 |
| 530 | 0 | 0 | 0 | 0 | 0 | 0 |
| 543 | 0 | 0 | 0 | 0 | 0 | 0 |
| 550 | **27** | 4 | 7 | 15 | **23** | **20** |
| 551 | 2 | 0 | 1 | 1 | 1 | 1 |
| 553 | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total** | **38** | **6** | **9** | **19** | **27** | **24** |

Because slide `550` holds **27 / 38 (71.1%)** of all grid-covered `target_pool` mitoses, every method's selected positive count is dominated by slide `550`.

