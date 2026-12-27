# MIDOG++ Count-Error-Guided Region Selection Study — Report

- **Commit that produced the runs**: `3853bf667b245c6eb498518d263ebe4809c10251` (`3853bf6`, branch `main`; `git diff --stat 9d32e38 -- midogcx scripts configs` empty)
- **Final code commit for this submission**: `871c0d3` (Streamlit fast-preview inference mode, inference-mode tests, and notebook manifest refresh)
- **Earlier documentation commit**: `59597cfe9437b0bef2ec96977f8a545457e2a3ea` (`59597cf`, branch `main`, docs only: `docs/REPORT.md`, `docs/SEED7_RESULTS.md`, `docs/PILOT_V3_DIAGNOSIS.md`)
- **Frozen seed `20261026` baseline** *(local + Drive)*: `outputs/runs/20261221-143224_source_cov_s20261026/checkpoint_u1000.pth`
- **Seed `20261026` experiment** *(local + Drive, canonical)*: `outputs/experiments/20261221-192826_pilot_v3`
- **Seed `7` source run** *(local + Drive)*: `outputs/runs/20261223-224427_source_cov_seed7_s7` (`checkpoint_u500.pth`)
- **Seed `7` experiment** *(local + Drive)*: `outputs/experiments/20261223-230739_pilot_v3_seed7`
- **Scope**: Factual synthesis from saved artefacts and `docs/`. No training was performed to produce this report. One read-only inference benchmark was run for interface performance and is reported in Section 12. Seeds `20261026` and `7` are reported side by side and **never pooled or averaged**. **No claim of statistical superiority or equivalence** is made for any acquisition strategy. Values absent from readable saved artefacts are marked `not available`.

## Abstract

On the primary endpoint (**specimen-level MAE** on `target_assess`, `n = 10` melanoma specimens, `162` GT mitotic figures), `count_error` did **not** beat `source_only` in either seed: seed `20261026` MAE was **`9.5`** `[4.30, 15.10]` vs `source_only` **`6.4`** `[3.30, 10.80]` (paired ΔMAE **`+3.10`** `[+0.10, +6.20]`) and `random` **`11.0`** `[4.80, 18.80]` (exploratory paired ΔMAE `-1.50` `[-4.20, +0.90]`); seed `7` MAE was **`11.6`** `[5.70, 18.50]` vs `source_only` **`8.1`** `[2.50, 16.90]` (paired ΔMAE **`+3.50`** `[0.00, +7.30]`) and `random` **`9.9`** `[5.10, 14.80]` (exploratory paired ΔMAE `+1.70` `[-1.00, +4.90]`). Two pre-set falsification criteria were **triggered**: Criterion 1 (`count_error` vs `random` with overlapping CIs) was **triggered in both seeds**, and Criterion 4 (no adaptation branch improves on `source_only`) was **triggered on interval readings in both seeds** (meaning **no reliable improvement was shown**, not that improvement was ruled out) and on **MAE point estimates in seed `20261026`** (not triggered on MAE point estimates in seed `7`, where `learned_loss` was `5.8` and `density` was `6.9` vs `8.1`, both CIs spanning zero). Criterion 2 (indistinguishable from `density` / `learned_loss`) was **not triggered** in either seed, and Criterion 3 (MAE win only via fewer detections) was **not applicable** in either seed because `count_error` did not improve MAE over `source_only`. Because earlier pilot `target_assess` results existed before the threshold-floor (`20261124-220803_pilot` only) and positive-crop (`20261124-220803_pilot` and `20261219-193250_pilot_v2`) changes, `pilot_v3` and `pilot_v3_seed7` are **not fully blind**. No superiority or equivalence claim is made.

---

## 1. Research Question

Under an equal annotated tissue-area budget (`20%` of candidate pool tissue area), does ranking unlabelled human cutaneous melanoma regions by predicted mitotic counting error (`|n_r − y_r|`) reduce specimen-level mitotic counting error on independent melanoma assessment specimens relative to four baseline rules (`random`, `uncertainty`, `density`, `learned_loss`)?

- **Primary endpoint**: specimen-level mean absolute counting error (**MAE**) on `target_assess`.
- **Co-primary / required companion endpoint**: localisation (**Precision**, **Recall**, **F1**, and raw **TP / FP / FN** counts). A counting improvement paired with collapsed localisation is not treated as a win, because FP and FN can cancel inside `|N_pred − N_GT|`.
- **Pre-stated stance**: no superiority is claimed in advance; a null or negative result is a valid outcome.

---

## 2. Data and Cohort

### 2.1 Dataset Provenance (`docs/DATASET_AUDIT.md`)

- Source: MIDOG++ official manifest (`data/metadata/datasets_xvalidation.csv`, 31,405 bytes, SHA-256 `211140f590199d50...`) and annotation JSON (`data/metadata/MIDOG++.json`, 2,759,851 bytes, SHA-256 `8c87ab4276eb11f6...`).
- Verified corpus counts: `503` supervised-eligible specimens in manifest (`254` Human, `249` Canine; `392` official train, `111` official test), `553` JSON image records (`50` JSON-only records `151.tiff`–`200.tiff` carry `0` annotations and are excluded), `26,286` annotations (`11,937` category 1 `mitotic figure`, `14,349` category 2 `not mitotic figure`).
- Scanner label normalisation: raw `Hamammatsu XR` (breast) and `Hamamatsu XR` (melanoma, neuroendocrine) are normalised to `Hamamatsu XR` based on shared origin and mutually exclusive usage. This is a documented normalisation judgement, not a published dataset assertion.
- Official test split (`111` specimens): **untouched**.
- Historical Mac pilot specimens (`[1, 24, 34, 39, 72, 78, 94, 134, 139, 400, 401, 402, 404, 526, 535, 542, 548]`): **excluded outright**.

### 2.2 Frozen Development Cohort (`configs/cohort_v1.yaml`, `data/splits/cohort_v1.json`)

55 official training records (digest `521a7466…`, total download `7.51 GiB` per `docs/DATASET_AUDIT.md` / `7.6 GiB` on disk per `PROJECT_STATUS.md`), strictly disjoint across five roles:

| Role | Specimens (`n`) | Tumour / Origin / Scanner | Total Mitotic Figures | Grid Regions (`tissue >= 0.5`) | Grid Area (mm²) | Grid-Covered Positive Boxes (Regions) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `source_train` | 20 | Breast / UMC Utrecht / Aperio CS2, Hamamatsu S360, Hamamatsu XR | 178 | 745 | 5.910 | 25 (24) |
| `source_calib` | 5 | Breast / UMC Utrecht / Aperio CS2, Hamamatsu S360, Hamamatsu XR | 24 | 232 | 1.870 | 7 (7) |
| `source_assess` | 8 | Breast / UMC Utrecht / Aperio CS2, Hamamatsu S360, Hamamatsu XR | 57 | 455 | 3.766 | 19 (18)* |
| `target_pool` | 12 | Melanoma / UMC Utrecht / Hamamatsu XR | 161 | 468 | 3.620 | 38 (37) |
| `target_assess` | 10 | Melanoma / UMC Utrecht / Hamamatsu XR | 162 | 495 | 4.054 | 44 (38) |
| **Total** | **55** | — | **582** | **2,395** | **19.220** | **133 (124)** |

*\*Verified directly in `data/splits/regions.csv`*: `source_assess` has `19` positive **boxes** across `18` positive **regions** (`{11: 3, 43: 3, 67: 3, 114: 9}`, plus `7` positive regions in `source_calib` = `25` positive regions across `687` predictor-training regions). Slide `101` (`source_calib`) has `0` grid regions passing `tissue >= 0.5`, leaving `12` slides (`687` regions) for error-predictor fitting.

- Normalisation statistics (computed from `source_train` only): mean `[0.7953, 0.5890, 0.7460]`, std `[0.1145, 0.1550, 0.1049]`.
- Exact specimen IDs (`configs/cohort_v1.yaml`):
  - `source_train`: `[3, 8, 23, 38, 40, 48, 60, 69, 75, 76, 79, 92, 98, 105, 112, 122, 126, 127, 132, 138]`
  - `source_calib`: `[16, 63, 99, 101, 103]`
  - `source_assess`: `[11, 25, 43, 67, 91, 114, 119, 135]`
  - `target_pool`: `[505, 506, 509, 511, 513, 525, 529, 530, 543, 550, 551, 553]`
  - `target_assess`: `[515, 518, 521, 523, 524, 527, 532, 536, 546, 549]`

---

## 3. Related Work
MIDOG++ provides 503 specimens from seven tumour types with 11,937 labelled
mitotic figures [4, 8] and is the data source for this study. A
leave-one-domain-out audit of MIDOG++ reported that accuracy, calibration and
count error can move in different directions under domain shift [5], which
supports reporting counting and detection measures together.

Active learning aims to spend a limited annotation budget on informative
samples. Yoo and Kweon train a small module to predict the target network's
loss on unlabelled inputs [3]; our learned-loss baseline is inspired by this
idea but uses a separate region-level regressor. For object detection, PPAL
combines uncertainty-based and diversity-based sampling [7].

In pathology, active learning has been applied to mitotic figure detection
and classification in glioblastoma [1] and to nucleus detection when
unlabelled data contain unknown classes [2].

In crowd counting, Xu et al. select regions whose predictions are
inconsistent across image scales [6]. Our study instead asks whether predicted
mitotic counting error is a useful criterion for choosing regions when
adapting a breast-trained detector to melanoma.

---

## 4. Methods

### 4.1 Detector Architecture and Class Convention

- Model: `torchvision` `retinanet_resnet50_fpn_v2` (`362` state tensors, `36.4 M` parameters, `170` trainable with `trainable_backbone_layers = 3`).
- Initialisation: COCO weights for backbone, FPN, and box head; classification head (`cls_logits`) reinitialised for `num_classes = 2` (background `0`, mitotic figure `1`). Not MIDOG++ pretrained.
- Annotations: MIDOG++ category `1` maps to label `1`; category `2` (`not mitotic figure`) is excluded as a foreground target.
- Inference: `512×512` sliding window, stride `460` (`10%` overlap), batch size `4`, raw score floor `0.01`, thresholds applied offline.

### 4.2 Candidate Regions and Equal-Area Budget

- Non-overlapping `512×512` grid with `tissue_px / (width * height) >= 0.5` (`midogcx/data/patches.py:76`). Physical tissue area uses per-specimen TIFF pixel spacing (`tissue_pixels × spacing_x_um × spacing_y_um`).
- Acquisition budget: `20%` of `target_pool` total candidate tissue area = **`0.724015 mm²`**. Regions are admitted in descending rank order; a region that would exceed remaining budget is skipped and scanning continues.

### 4.3 Five Acquisition Strategies

All strategies see only unlabelled information (detector outputs, region geometry, tissue mask):

1. `random`: seeded uniform permutation.
2. `uncertainty`: sum of binary entropy `h(s)` over detections within `±0.1` of the locked threshold (`0` if none).
3. `density`: predicted mitotic figures per mm² of tissue at the locked threshold.
4. `learned_loss`: `HistGradientBoostingRegressor` predicting per-region detector loss.
5. `count_error` (proposed): identical regressor family, hyperparameters, and features, predicting per-region absolute counting error `|n_r − y_r|` under the locked threshold.

An optional sixth rule (`scale_disagreement`) exists in code but is excluded from the primary comparison.

- **Predictor fitting**: trained strictly on `error_training_roles = ["source_calib", "source_assess"]` (`687` regions across `12` slides; no `target_pool` or `target_assess` labels used). Hyperparameters (`configs/base.yaml`): `max_depth = 3`, `max_iter = 200`, `learning_rate = 0.05`, `min_samples_leaf = 20`, `l2_regularization = 1.0`, `n_splits = 5` (`GroupKFold` by specimen). `midogcx/models/error_predictor.py:161` hardcodes `random_state = 0` inside `RegionRegressor._new_model()`.

### 4.4 Source Training and Target Adaptation

- **Source baseline (`source_cov` / `source_cov_seed7`)**: `1,500` updates on `source_train` (745 grid regions + 178 jittered positive-centred `512×512` crops = `923` items, `202` positive items; `positive_crops = true`, `positive_crop_jitter_px = 128`), `batch_size = 2`, `lr_head = 5e-4`, `lr_backbone = 5e-5`, `weight_decay = 1e-4`, `warmup_updates = 50`, `fraction_positive = 0.5`, `grad_clip = 10.0`, `replay_probability = 0.0`, `checkpoint_every = 250`, `deterministic = true` (note: `source_cov/config.json` omits `training.deterministic`, while `source_cov/train_summary.json` records `"deterministic": true` in `train_config`).
- **Target adaptation (all 5 branches per seed)**: reloaded fresh from the seed's frozen source checkpoint, `500` updates on the selected `target_pool` regions only, `batch_size = 2`, `lr_head = 5e-4`, `lr_backbone = 5e-5`, `warmup_updates = 50`, `weight_decay = 1e-4`, `grad_clip = 10.0`, `fraction_positive = 0.5`, `replay_probability = 0.0`, `positive_crops = false`. Linear warmup to update `50`, cosine decay to `0` at update `500`.

### 4.5 Evaluation Pipeline (`docs/EVALUATION_PROTOCOL.md`)

Fixed order for every method:
1. Strict `score > threshold` filter (threshold locked on `source_calib` pooled F1 over `[0.05, 0.99]`, step `0.01`).
2. Whole-specimen greedy centre-distance NMS (`nms_radius_px = 25.0`).
3. Deterministic greedy global-nearest one-to-one matching within `match_radius_um = 7.5` (physical spacing).
4. Compute TP / FP / FN, predicted count `TP + FP`, GT count `TP + FN`, absolute count error `|N_pred − N_GT|`, signed bias `N_pred − N_GT`.

Empty-case convention: Precision = Recall = F1 = `0.0` for zero-denominator cases. Headline `comparison.csv` reports **pooled** Precision / Recall / F1 and macro **MAE / Bias** across the `10` `target_assess` specimens (`162` GT mitotic figures). Paired comparisons in `paired_comparisons.json` report **macro per-specimen** mean differences with specimen-level bootstrap 95% CIs (`1,000` resamples in `configs/base.yaml` and saved outputs; `docs/EVALUATION_PROTOCOL.md` originally noted 2,000 for paired comparisons—see §8).

---

## 5. Pre-Set Criteria

### 5.1 Source Baseline Selection & Gate (`PROJECT_STATUS.md`, `notebooks/colab_pipeline.ipynb`)

Locked before running the acquisition experiment, using **source roles only** (`target_roles_used: []`):
- Threshold locked on `source_calib` pooled F1 over `[0.05, 0.99]`, step `0.01`.
- Selection across `u250, u500, u750, u1000, u1250, u1500`: highest pooled F1 on `source_assess`; among candidates within `0.01` F1 of the best, fewest updates wins.
- Gate required to proceed to the acquisition pilot (`0.05` above prior best `0.176` / `0.316`):
  - `source_assess` F1 `>= 0.226`
  - `source_calib` F1 `>= 0.366`
  - `source_assess` raw detections (score floor `0.01`) `>= 1,000`

### 5.2 Falsification Criteria (`docs/METHODOLOGY.md §9`) and Outcomes per Seed

Outcomes are led by the primary endpoint (**MAE** on `target_assess`). Each criterion is rated **triggered**, **not triggered**, or **not applicable** separately per seed.

| # | Criterion (`docs/METHODOLOGY.md §9`) | Seed `20261026` Status & Evidence | Seed `7` Status & Evidence |
| --- | --- | --- | --- |
| 1 | `count_error` is no better than `random` at equal area in both seeds, with overlapping CIs. | **Triggered** — MAE `9.5` `[4.30, 15.10]` vs `random` `11.0` `[4.80, 18.80]`; exploratory paired ΔMAE `-1.50` `[-4.20, +0.90]` (overlapping CIs, Δ CI spans `0`). F1 `0.454` vs `0.364`, paired ΔF1 `+0.1012` `[-0.0049, +0.2121]`. | **Triggered** — MAE `11.6` `[5.70, 18.50]` vs `random` `9.9` `[5.10, 14.80]`; exploratory paired ΔMAE `+1.70` `[-1.00, +4.90]` (worse point estimate, overlapping CIs). F1 `0.346` vs `0.347`, paired ΔF1 `-0.0365` `[-0.1836, +0.0962]`. |
| 2 | `count_error` is indistinguishable from `density` or `learned_loss` (top-20% overlap near `1.0`, near-identical MAE). | **Not triggered** — MAE `9.5` vs `density` `10.7` (`1.2` diff) and `learned_loss` `11.0` (`1.5` diff); top-20% overlap `0.35` (`density`) and `0.05` (`learned_loss`). | **Not triggered** — MAE `11.6` vs `density` `6.9` (`4.7` diff) and `learned_loss` `5.8` (`5.8` diff); top-20% overlap `0.45` (`density`) and `0.30` (`learned_loss`). |
| 3 | `count_error` wins on MAE only by producing fewer detections so that P/R and F1 degrade beyond what a counting gain justifies. | **Not applicable** — `count_error` did **not** improve MAE over `source_only` (`9.5` vs `6.4`, paired ΔMAE `+3.10` `[+0.10, +6.20]`). Raw detections fell (`2,030` vs `38,208`), recall fell (`0.321` vs `0.377`), precision rose (`0.776` vs `0.526`), F1 `0.454` vs `0.439`. *(vs `random`, MAE `9.5` vs `11.0` and F1 `0.454` vs `0.364`.)* | **Not applicable** — `count_error` did **not** improve MAE over `source_only` (`11.6` vs `8.1`, paired ΔMAE `+3.50` `[0.00, +7.30]`). Raw detections fell (`2,181` vs `166,013`), recall fell (`0.222` vs `0.346`), precision rose (`0.783` vs `0.293`), F1 `0.346` vs `0.317`. *(vs `random`, MAE `11.6` vs `9.9` and F1 `0.346` vs `0.347`.)* |
| 4 | No adaptation branch improves on unadapted `source_only`. *(Point-estimate and interval readings stated separately. Here, "triggered" on intervals means **no reliable improvement was shown**, not that improvement was ruled out.)* | **Point estimate: Triggered** — all 5 adapted branches have higher MAE than `source_only` (`6.4`): `8.4`, `9.5`, `10.7`, `11.0`, `11.0` (ΔMAE `+2.00` to `+4.60`). *(On pooled F1, 3 branches exceed `0.439`: `uncertainty` `0.475`, `count_error` `0.454`, `density` `0.452`.)* <br> **Interval (95% CI): Triggered** — no reliable improvement was shown: no branch has a paired ΔMAE 95% CI strictly below `0` (4 of 5 strictly `> 0`; `uncertainty` `[-0.90, +4.70]`), and no branch has a paired ΔF1 95% CI excluding `0`. This does not rule out improvement within the intervals that cross `0`. | **Point estimate: Not triggered** — 2 of 5 branches have lower MAE than `source_only` (`8.1`): `learned_loss` (`5.8`, ΔMAE `-2.30`) and `density` (`6.9`, ΔMAE `-1.20`); the other 3 are worse (`9.9`, `11.6`, `12.4`). <br> **Interval (95% CI): Triggered** — no reliable improvement was shown: no branch has a paired ΔMAE 95% CI strictly below `0` (`learned_loss` `[-11.20, +3.50]`, `density` `[-7.30, +3.40]`), and no branch has a paired ΔF1 95% CI excluding `0`. This does not rule out improvement within those wide intervals. |

---

## 6. Results (Seeds `20261026` and `7` Side by Side — Never Averaged)

### 6.1 Source Baseline Selection (Source Roles Only)

Both seeds passed all three gate criteria.

| Seed | Selected Update | Locked Thr | `source_calib` F1 | `source_assess` F1 | `source_assess` P / R | `source_assess` TP / FP / FN | `source_assess` AP | `source_assess` Raw Dets | `near_best_updates` | Gate |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | :---: |
| `20261026` | `u1000` | `0.80` | `0.468` | `0.563` | `0.692 / 0.474` | `27 / 12 / 30` | `0.536` | `8,880` | `[1000]` | PASS |
| `7` | `u500` | `0.81` | `0.5490` | `0.4898` | `0.5854 / 0.4211` | `24 / 17 / 33` | `0.4922` | `84,288` | `[500, 1000, 1250]` | PASS |

Per-update `source_assess` F1 (source-only sweep):
- Seed `20261026`: `u250=0.495`, `u500=0.509`, `u750=0.375`, **`u1000=0.563`**, `u1250=0.432`, `u1500=0.419`.
- Seed `7`: `u250=0.3864`, **`u500=0.4898`**, `u750=0.4742`, `u1000=0.4800`, `u1250=0.4889`, `u1500=0.4598`.

### 6.2 Target Assessment Headline Results (`comparison.csv`, `n = 10` specimens, `162` GT)

- Seed `20261026` (`pilot_v3`): baseline `u1000`, locked threshold **`0.80`**.
- Seed `7` (`pilot_v3_seed7`): baseline `u500`, locked threshold **`0.81`**.
- `target_assess` raw detection count for `source_only` in seed `7` (`166,013`) was counted directly from the local saved `outputs/experiments/20261223-230739_pilot_v3_seed7/metrics/source_only_predictions.json` (`17,454,207` B) with no new inference.

#### Seed `20261026` (`pilot_v3`, threshold `0.80`)

| Method | Precision | Recall | F1 | TP / FP / FN | MAE | Signed Bias | MAE 95% CI | Raw Dets (`>=0.01`) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: |
| `source_only` | 0.526 | 0.377 | 0.439 | 61 / 55 / 101 | 6.4 | -4.6 | [3.30, 10.80] | 38,208 |
| `uncertainty` | 0.731 | 0.352 | 0.475 | 57 / 21 / 105 | 8.4 | -8.4 | [3.20, 15.00] | 1,215 |
| `count_error` | 0.776 | 0.321 | 0.454 | 52 / 15 / 110 | 9.5 | -9.5 | [4.30, 15.10] | 2,030 |
| `density` | 0.891 | 0.302 | 0.452 | 49 / 6 / 113 | 10.7 | -10.7 | [4.80, 17.60] | 1,103 |
| `learned_loss` | 0.769 | 0.247 | 0.374 | 40 / 12 / 122 | 11.0 | -11.0 | [5.90, 16.30] | 2,878 |
| `random` | 0.750 | 0.241 | 0.364 | 39 / 13 / 123 | 11.0 | -11.0 | [4.80, 18.80] | 1,332 |

#### Seed `7` (`pilot_v3_seed7`, threshold `0.81`)

| Method | Precision | Recall | F1 | TP / FP / FN | MAE | Signed Bias | MAE 95% CI | Raw Dets (`>=0.01`) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: |
| `source_only` | 0.293 | 0.346 | 0.317 | 56 / 135 / 106 | 8.1 | +2.9 | [2.50, 16.90] | 166,013 |
| `learned_loss` | 0.577 | 0.370 | 0.451 | 60 / 44 / 102 | 5.8 | -5.8 | [3.30, 8.30] | 5,373 |
| `density` | 0.516 | 0.296 | 0.376 | 48 / 45 / 114 | 6.9 | -6.9 | [3.40, 10.70] | 11,260 |
| `random` | 0.619 | 0.241 | 0.347 | 39 / 24 / 123 | 9.9 | -9.9 | [5.10, 14.80] | 5,631 |
| `count_error` | 0.783 | 0.222 | 0.346 | 36 / 10 / 126 | 11.6 | -11.6 | [5.70, 18.50] | 2,181 |
| `uncertainty` | 0.816 | 0.191 | 0.310 | 31 / 7 / 131 | 12.4 | -12.4 | [6.30, 19.30] | 2,922 |

### 6.3 Paired Per-Specimen Comparisons vs `source_only` (`paired_comparisons.json`)

Macro per-specimen mean differences (`method − source_only`) across `10` `target_assess` specimens with `1,000` specimen-level bootstrap resamples:

| Comparison | Seed `20261026` ΔF1 [95% CI] | Seed `7` ΔF1 [95% CI] | Seed `20261026` ΔMAE [95% CI] | Seed `7` ΔMAE [95% CI] | Seed `20261026` ΔBias [95% CI] | Seed `7` ΔBias [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| `random` − `source_only` | -0.0018 [-0.1606, +0.1750] | +0.0216 [-0.1572, +0.1776] | +4.60 [+1.10, +8.60] | +1.80 [-4.00, +7.10] | -6.40 [-9.90, -3.30] | -12.80 [-26.70, -4.20] |
| `uncertainty` − `source_only` | +0.1179 [-0.0142, +0.2688] | -0.0369 [-0.1369, +0.0711] | +2.00 [-0.90, +4.70] | +4.30 [+0.40, +8.20] | -3.80 [-6.10, -1.40] | -15.30 [-32.40, -4.90] |
| `density` − `source_only` | +0.1036 [-0.0510, +0.2775] | +0.0803 [-0.0304, +0.1988] | +4.30 [+1.00, +7.70] | -1.20 [-7.30, +3.40] | -6.10 [-9.00, -3.10] | -9.80 [-23.30, -1.80] |
| `learned_loss` − `source_only` | -0.0365 [-0.1120, +0.0417] | +0.1366 [-0.0186, +0.2789] | +4.60 [+1.50, +8.00] | -2.30 [-11.20, +3.50] | -6.40 [-9.40, -3.50] | -8.70 [-20.10, -1.10] |
| `count_error` − `source_only` | +0.0994 [-0.0484, +0.2588] | -0.0149 [-0.1343, +0.0866] | +3.10 [+0.10, +6.20] | +3.50 [0.00, +7.30] | -4.90 [-7.50, -2.10] | -14.50 [-31.50, -4.20] |

*Direction note*: negative ΔMAE indicates lower absolute count error than `source_only`; negative ΔBias indicates stronger under-counting relative to `source_only`.

### 6.4 Error-Predictor Diagnostics (`predictor_report.json`)

Fitted on `687` source regions across `12` specimens (`source_calib` + `source_assess`, 5-fold `GroupKFold`, no `target_pool` labels):

| Predictor | Metric | Seed `20261026` | Seed `7` |
| --- | --- | ---: | ---: |
| `count_error` (`abs_count_error`) | Non-zero / Total (`fraction_zero`) | 23 / 687 (`0.966521`) | 22 / 687 (`0.967977`) |
| `count_error` | All-zero MAE (`= mean`) | `0.033479` | `0.033479` |
| `count_error` | OOF MAE | `0.050362` | `0.062594` |
| `count_error` | OOF Spearman | `0.234247` | `0.110621` |
| `count_error` | In-sample MAE | `0.035238` | `0.044806` |
| `count_error` | In-sample Spearman | `0.309174` | `0.298795` |
| `learned_loss` (`detector_loss`) | Non-zero / Total (`fraction_zero`) | not available | not available |
| `learned_loss` | OOF MAE | `1.833253` | `3.149543` |
| `learned_loss` | OOF Spearman | `0.398721` | `0.317368` |
| `learned_loss` | In-sample MAE | `1.358619` | `2.391775` |
| `learned_loss` | In-sample Spearman | `0.464351` | `0.503561` |

*Note: exact unrounded seed `20261026` `learned_loss_target.insample_mae` verified in Drive `pilot_v3/predictor_report.json`: `1.3586191340049263`.*

### 6.5 Selection Audit (`selections/*.json`, budget = `0.724015 mm²`)

| Strategy | Regions (`s20261026` / `s7`) | Specimens of 12 (`s20261026` / `s7`) | Used Area mm² (`s20261026` / `s7`) | Positive Boxes (`s20261026` / `s7`) | Positive Regions (`s20261026` / `s7`) | Dominant Slide (`s20261026` / `s7`) |
| --- | --- | --- | --- | --- | --- | --- |
| `random` | 99 / 98 | 12 / 12 | 0.723916 / 0.723773 | 6 / 15 | 6 / 15 | `550` (17) / `550` (22) |
| `uncertainty` | 80 / 80 | 7 / 7 | 0.724000 / 0.723905 | 9 / 7 | 9 / 7 | `505` (54) / `505` (54) |
| `density` | 82 / 80 | 7 / 7 | 0.723992 / 0.723952 | 19 / 14 | 18 / 14 | `505` (54) / `505` (54) |
| `learned_loss` | 95 / 92 | 10 / 9 | 0.723638 / 0.723796 | 27 / 21 | 26 / 20 | `550` (36) / `550` (31) |
| `count_error` | 89 / 96 | 9 / 11 | 0.723652 / 0.723690 | 24 / 27 | 23 / 26 | `550` (38) / `550` (36) |

Key pairwise Jaccard overlaps of selected region IDs:
- `uncertainty` vs `density`: **`0.7609`** (`70/92`, seed `20261026`) and **`0.7204`** (`67/93`, seed `7`).
- `learned_loss` vs `count_error`: **`0.4264`** (`55/129`, seed `20261026`) and **`0.3723`** (`51/137`, seed `7`).

### 6.6 Cross-Seed Pattern Summary (Descriptive Only)

- **Observed in both seeds**:
  - Every adapted branch raises pooled precision relative to `source_only` and yields a strictly negative ΔBias 95% CI vs `source_only` (stronger under-counting).
  - No strategy has a paired ΔF1 95% CI vs `source_only` excluding zero in either seed.
  - The same two selection clusters appear: `uncertainty` + `density` (both selecting `54` regions on slide `505`, Jaccard `0.72–0.76`), and `learned_loss` + `count_error` (both concentrating `31–38` regions on slide `550`, Jaccard `0.37–0.43`).
  - The `count_error` target is ~97% zero (`23/687` and `22/687` non-zero), with OOF MAE worse than a constant-zero baseline (`0.0504` and `0.0626` vs `0.0335`).
- **Differs across seeds**:
  - Method ordering on F1 and MAE flips: `uncertainty` is highest-F1 in seed `20261026` (`0.475`, MAE `8.4`) and lowest in seed `7` (`0.310`, MAE `12.4`); `learned_loss` is second-lowest in seed `20261026` (`0.374`, MAE `11.0`) and highest in seed `7` (`0.451`, MAE `5.8`).
  - In seed `20261026` all five adapted branches have higher MAE than `source_only` (`+2.0` to `+4.6`), whereas in seed `7` `learned_loss` (`-2.3`) and `density` (`-1.2`) have lower point-estimate MAE than `source_only` (both 95% CIs span zero).
  - `source_only` bias sign flips from `-4.6` (seed `20261026`) to `+2.9` (seed `7`, largely reflecting slide `527` having `89` predictions vs `43` GT, `signed_bias = +46`, verified in `pilot_v3_seed7/metrics/source_only.json`).
  - Source-only selection chose `u1000` (seed `20261026`) vs `u500` (seed `7`).

---

## 7. Post-Hoc Analyses (**Exploratory Only**)

All analyses below were computed after viewing `pilot_v3` / `pilot_v3_seed7` outputs and must **not** be used to select thresholds, checkpoints, or strategies.

### 7.1 Exploratory: Threshold-Free Descriptive AP on `target_assess`

Computed read-only with the repository's existing evaluator (`midogcx.evaluation.evaluate.average_precision_specimens`, `nms_radius_px = 25.0`, `match_radius_um = 7.5`) from the local saved `metrics/*_predictions.json` files (zero run outputs written). All six seed `20261026` AP values were reproduced first to 4 decimal places as a verification check (`density` `0.499116`, `count_error` `0.485124`, `uncertainty` `0.426389`, `learned_loss` `0.408501`, `source_only` `0.373916`, `random` `0.338344`). These AP values are **descriptive** only and are not used for threshold, checkpoint, or strategy selection.

| Method | Seed `20261026` Descriptive AP | Seed `7` Descriptive AP |
| --- | ---: | ---: |
| `density` | 0.4991 | 0.3353 |
| `count_error` | 0.4851 | 0.3480 |
| `uncertainty` | 0.4264 | 0.3114 |
| `learned_loss` | 0.4085 | 0.4019 |
| `source_only` | 0.3739 | 0.2595 |
| `random` | 0.3383 | 0.3063 |

### 7.2 Exploratory: `target_pool` Grid-Coverage Audit (`docs/PILOT_V3_DIAGNOSIS.md §3`, Addendum §5)

- Of `161` mitotic figures in `target_pool`, only **`38 / 161 (23.6%)`** across `37` positive regions lie inside the `468` candidate grid regions (`tissue >= 0.5`). The remaining **`123 / 161 (76.4%)`** are excluded before acquisition starts.
- Slide `550` alone contains **`27 / 38 (71.1%)`** of all grid-covered `target_pool` mitoses, so strategies that select more slide `550` regions have access to a larger share of the grid-covered positives.
- Cells with `tissue < 0.5` were never written to `data/splits/regions.csv` (min fraction `0.500000` across all `2,395` rows).

### 7.3 Exploratory: Lower Raw Detection Counts & Near-Zero Adaptation Training Loss (Seed `20261026`)

- At `score >= 0.01`, adapted branches in `pilot_v3` emit `1,103–2,878` raw detections vs `38,208` for `source_only` (`-92.5%` to `-97.1%`).
- Every `pilot_v3` adapted branch drops classification loss below `0.01` by update `100` (`u=20` for `uncertainty`), with `6–26` positive regions revisited roughly `20–83` times under `fraction_positive = 0.5`, `batch_size = 2`, `replay_probability = 0.0`, and `positive_crops = false`.
- In seed `7`, adapted branches emit `2,181–11,260` raw detections at `score >= 0.01` vs `166,013` for `source_only` (`-93.2%` to `-98.7%`).

### 7.4 Exploratory: Paired Macro Recall Deltas and Comparisons vs `random`

Computed from per-specimen `metrics/*.json` rows with `1,000` paired bootstrap resamples (`seed = 20261026`):

| Comparison | Seed `20261026` ΔRecall [95% CI] | Seed `7` ΔRecall [95% CI] | Seed `20261026` ΔF1 [95% CI] | Seed `7` ΔF1 [95% CI] | Seed `20261026` ΔMAE [95% CI] | Seed `7` ΔMAE [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| `uncertainty` − `random` | +0.1285 [+0.0572, +0.2085] | -0.0493 [-0.1940, +0.1192] | +0.1197 [+0.0571, +0.1911] | -0.0586 [-0.2401, +0.1572] | -2.60 [-4.80, -0.50] | +2.50 [-0.20, +5.60] |
| `density` − `random` | +0.0775 [+0.0166, +0.1646] | +0.0585 [-0.0515, +0.1749] | +0.1053 [+0.0313, +0.2066] | +0.0587 [-0.0592, +0.2032] | -0.30 [-2.00, +1.60] | -3.00 [-5.30, -0.80] |
| `learned_loss` − `random` | -0.0400 [-0.1437, +0.0740] | +0.1194 [-0.0203, +0.2989] | -0.0347 [-0.1754, +0.1056] | +0.1150 [-0.0266, +0.3118] | +0.00 [-3.70, +3.40] | -4.10 [-8.20, -0.60] |
| `count_error` − `random` | +0.0869 [-0.0026, +0.1886] | -0.0404 [-0.1392, +0.0605] | +0.1012 [-0.0049, +0.2121] | -0.0365 [-0.1836, +0.0962] | -1.50 [-4.20, +0.90] | +1.70 [-1.00, +4.90] |

*Note*: macro per-specimen ΔRecall can differ in sign from pooled recall because low-count specimens weigh equally with high-count specimens.

---

## 8. Deviations and Resumes

### 8.1 Deliberate Protocol Deviations and Blindness Status

**Non-blindness disclosure**: Earlier exploratory pilot `target_assess` results existed before each protocol change, so `pilot_v3` and `pilot_v3_seed7` are **not fully blind** with respect to `target_assess`, even though neither change used `target_assess` labels or thresholds directly. Based on run and commit timestamps, the prior `target_assess` results that existed before each change were:
- Before the **threshold-floor change** (`4094ce0`, `2026-11-25 10:55:32 +0530`): **`20261124-220803_pilot` only** (local files written `2026-11-25 10:26:59–10:27:29 +0530`; threshold `0.51`). `20261219-193250_pilot_v2` had **not** run yet.
- Before the **positive-crop change** (`9d32e38`, `2026-12-21 16:33:42 +0530`): **both `20261124-220803_pilot` and `20261219-193250_pilot_v2`** (the latter recorded in `PROJECT_STATUS.md` at commit `eb5007b`, `2026-12-20 08:32:00 +0530`).

1. **Threshold search floor lowered (`0.50` → `0.05`, commit `4094ce0`, `2026-11-25 10:55:32 +0530`)**: *Followed* `20261124-220803_pilot` **only** (not `pilot_v2`, which ran on `2026-12-19`). **Contemporaneous documented reason** (recorded directly in the `4094ce0` commit message, `configs/base.yaml`, and `docs/EVALUATION_PROTOCOL.md`, *not* written retrospectively): *"the pilot's heads concentrate scores under 0.5, so a 0.50 search floor pinned the selected threshold to the grid's left edge and hid the recall the detector has"*; `configs/base.yaml` and `docs/EVALUATION_PROTOCOL.md` in the same commit record that only **`0.6%` of raw detections reached `0.5`** in the first pilot. Note that `4094ce0` lowered the search floor on `source_calib` and added `calibration_predictions.json` for offline sweep provenance, while the `0.6%` observation refers to the first pilot's raw detections broadly rather than specifying a separate `source_calib`-only artifact in that commit message.
2. **Jittered positive crops in `source_train` only (`source_cov` / `source_cov_seed7`, commit `9d32e38`, `2026-12-21 16:33:42 +0530`)**: *Followed* both `20261124-220803_pilot` and `20261219-193250_pilot_v2` (committed `2026-12-20`, commit `eb5007b`). Documented source-side reason: grid-only source baselines were weak on their own breast domain (`source_calib` / `source_assess` F1 `0.316 / 0.176` at `500` updates and `0.216 / 0.118` at `3,000` updates) because the `745` grid regions covered only `25/178` `source_train` mitoses; adding `178` positive-centred `512×512` crops (`±128 px` jitter, `923` items total) covered `178/178` `source_train` mitoses while leaving evaluation, calibration, `target_pool`, and budget on the frozen `2,395`-region grid.
3. **Empty-case metric convention**: returns F1 = `0.0` instead of the official `1e-6` smoothing (which scores all-empty predictions as F1 = `1.0`).
4. **Bootstrap resample count**: `configs/base.yaml` and saved outputs use `1,000` resamples for paired comparisons (whereas `docs/EVALUATION_PROTOCOL.md` line 112 mentions `2,000`).
5. **Earlier exploratory / superseded runs** (`PROJECT_STATUS.md`): `source_baseline` (`500` updates, `source_calib` F1 `0.316` / `source_assess` F1 `0.176`), `source_baseline_long` (`4,000` updates, selected `u3000`, F1 `0.216` / `0.118`), `pilot` (`20261124-220803_pilot`), and `pilot_v2` (`20261219-193250_pilot_v2`, stopped and resumed with `--resume`). A `n_splits` forwarding bug in `HistGradientBoostingRegressor` was fixed on 9 November 2026 (`tests/test_error_predictor.py`).

### 8.2 Runs and Resumes in the Reported Pair

- `20261223-224427_source_cov_seed7_s7`: single uninterrupted pass (`u1` → `u1500`; `train_summary.json` top-level `elapsed_s = 736.0s`, final logged `update = 1500` trace entry `731.2s`). Zero errors, zero resumes.
- `20261223-230739_pilot_v3_seed7`:
  - **Session 1 (`2026-12-23T23:07:39Z` – `2026-12-24T00:04:19Z`)**: completed `threshold.json`, both predictors + `predictor_report.json`, `ranking_overlap.json`, `selections/`, `metrics/source_only*`, `branches/random` (`1434.6s`), and `branches/uncertainty` (`1413.0s`). Interrupted immediately after creating `branches/density/` at `2026-12-24T00:04:19Z`.
  - **Session 2 (`2026-12-27`, `--resume`)**: reused `source_cov_seed7` (`u500`), `source_only`, `random`, and `uncertainty`; ran `branches/density` (`1348.0s`), `branches/learned_loss` (`1385.0s`), and `branches/count_error` (`1379.6s`); wrote `comparison.csv` and `paired_comparisons.json` at `06:25:52Z`.

---

## 9. Limitations

1. **Confounded domain shift**: target melanoma specimens are single-origin (UMC Utrecht) and single-scanner (Hamamatsu XR). Tumour-type shift and acquisition shift cannot be separated.
2. **Development data only**: all `55` specimens come from the official MIDOG++ training split; the official test split (`111` specimens) is untouched.
3. **Patient independence unproven**: MIDOG++ publishes no patient identifiers.
4. **Small cohorts & two seeds only**: `n = 12` `target_pool`, `n = 10` `target_assess`, and `2` seeds support feasibility diagnosis, not statistical significance, superiority, or equivalence claims.
5. **Equal area ≠ equal expert time**: budget is measured in mm², not annotation effort.
6. **Single detector family**: findings apply only to `retinanet_resnet50_fpn_v2` under these training/adaptation hyperparameters.
7. **Predictor transfer & sparsity**: predictors are trained on breast slides (`source_calib` + `source_assess`) and applied to melanoma; at threshold `0.80–0.81`, `count_error` is ~97% zero (`23/687` and `22/687` non-zero) with OOF MAE worse than always predicting `0`.
8. **Hardcoded regressor seed**: `midogcx/models/error_predictor.py:161` hardcodes `random_state = 0` inside `RegionRegressor._new_model()`, so the regressor's internal RNG does not vary with `project.seed` (though its source training inputs and targets still vary with each seed's source checkpoint).
9. **Candidate-grid truncation**: `tissue >= 0.5` excludes `123/161 (76.4%)` of `target_pool` mitoses before acquisition starts.
10. **Official evaluator parity**: greedy global-nearest matching is not proven identical to `evalutils` 0.3.1 on crowded ambiguous sets.
11. **Unavailable artefacts**:
    - `learned_loss` (`detector_loss`) `Non-zero / Total (fraction_zero)`: `not available` in `predictor_report.json` for both seeds.
    - Top-20% capture on the `687` source predictor-training regions: `not available` (per-region OOF table is not saved in `pilot_v3`).
    - Adapted-branch metrics/AP on `source_calib` / `source_assess`: `not available` (only `source_only` calibration predictions are saved).

---

## 10. Reproducibility Details

### 10.1 Code & Configs

- **Commit that produced the runs**: `3853bf667b245c6eb498518d263ebe4809c10251` (`3853bf6`, branch `main`; `git diff --stat 9d32e38 -- midogcx scripts configs` empty).
- **Final code commit for this submission**: `871c0d3` (Streamlit fast-preview inference mode, inference-mode tests, and notebook manifest refresh).
- **Earlier documentation commit**: `59597cfe9437b0bef2ec96977f8a545457e2a3ea` (`59597cf`, branch `main`; committed `docs/PILOT_V3_DIAGNOSIS.md`, `docs/SEED7_RESULTS.md`, and `docs/REPORT.md` only).
- **Config files**: `configs/base.yaml`, `configs/cohort_v1.yaml`.
- **Config fingerprints** (verified directly in Drive `config.json` files):
  - Seed `20261026` (`source_cov`): `d1a12552820ba91801c3a03ce54596c5aa24c3f3a7b1bdbe457303b085c79842`
  - Seed `20261026` (`pilot_v3`): `f6090531115731b8dfe5d17180f45f57a4a1fdca40c26539a1a38474af9a00b1`
  - Seed `7` (`source_cov_seed7`): `9a454a93400e1edd765c3d737c72fedb90d7efabfcf476cff64a679a148b4754`
  - Seed `7` (`pilot_v3_seed7`): `a7ba55d0efd595c895857399cf86561874d71a1d15e9208c29b5a423b47ab328`

### 10.2 Run Folders (Local + Drive)

All four reported run/experiment folders exist both locally under `outputs/` (git-ignored) and on Google Drive under `midogcx_project` (`1EDCo50xr6b5ygV7pn7aystWeZ36Mf8P6`). File counts, `.pth` counts, and exact byte sizes match between local and Drive for all four folders (content SHA-256 hashes cannot be verified via the Drive metadata API).

| Artefact | Path | Drive ID | Location Status |
| --- | --- | --- | --- |
| Seed `20261026` source baseline | `outputs/runs/20261221-143224_source_cov_s20261026` | `18QurWi97FnMYIj37P2m-9cAyZBRSjDnD` | Local + Drive (`24` files, `1,076,128,703` B, `7` `.pth`) |
| Seed `20261026` pilot **(canonical)** | `outputs/experiments/20261221-192826_pilot_v3` | `1ZbyI9CTrjVhW9MAxcw_m0v0-TvDn7DRn` | Local + Drive (`46` files, `735,136,173` B, `5` `.pth`; created `2026-12-21T19:28:26Z`) |
| Seed `20261026` pilot *(duplicate backup copy)* | `midogcx_results/20261221-192826_pilot_v3` | `16gOT68Vjhv9nWOi2SePMGjdxl0c1h4Wy` | Drive-only backup copy (copied `2026-12-22T19:02:32Z`, no checkpoints) |
| Seed `7` source baseline | `outputs/runs/20261223-224427_source_cov_seed7_s7` | `1gpHH1tX5DKZ9v4GBcNQbr_SeB6Oslu5u` | Local + Drive (`24` files, `1,102,227,955` B, `7` `.pth`) |
| Seed `7` pilot | `outputs/experiments/20261223-230739_pilot_v3_seed7` | `1X56mCdk7XU62ITTXiB6xcXty2U0faQxF` | Local + Drive (`46` files, `755,647,824` B, `5` `.pth`) |
| Colab notebook (Drive copy) | `colab_pipeline.ipynb` | `1miOAMdIF5A45j8wHxRfxlRykzO8APGix` | Drive copy holds saved seed-7 Colab outputs; local copy is clean (`0` outputs) |

*Duplicate `pilot_v3` check*: `1ZbyI9CTrjVhW9MAxcw_m0v0-TvDn7DRn` is **canonical** (created live during the `2026-12-21` run under `experiments/`). `16gOT68Vjhv9nWOi2SePMGjdxl0c1h4Wy` is a backup copy created `2026-12-22` under `midogcx_results/`. All checked top-level and `metrics/` files match identically in size and original modified timestamp (`comparison.csv` `677` B, `paired_comparisons.json` `9,788` B, `ranking_overlap.json` `58,533` B, `predictor_report.json` `1,178` B, `config.json` `2,254` B, `threshold.json` `12,828` B, `calibration_predictions.json` `733,424` B, and `metrics/*.json`); `branches/` and `selections/` subfolders were not exhaustively byte-hashed.

### 10.3 Seed-7 Replication Cell (`notebooks/colab_pipeline.ipynb`, Cell 29)

```python
import json, subprocess, sys
from pathlib import Path
import torch

# --- 0) Safety checks: GPU + exact Drive outputs path ---
if not torch.cuda.is_available():
    raise SystemExit("No GPU attached. Switch Runtime > Change runtime type > T4 GPU, then re-run this cell.")

from midogcx.config import load_config, resolve_path

EXPECTED_OUTPUTS = Path("/content/drive/MyDrive/midogcx_project/outputs").resolve()
cfg = load_config()
OUT_ROOT = resolve_path(cfg, "project.outputs").resolve()
if OUT_ROOT != EXPECTED_OUTPUTS:
    raise SystemExit(
        f"STOPPING: resolved project.outputs is {OUT_ROOT}, expected {EXPECTED_OUTPUTS}. "
        "Check Drive mount and repo checkout before running."
    )

RUNS_ROOT = OUT_ROOT / "runs"
EXPS_ROOT = OUT_ROOT / "experiments"

SEED = 7
SOURCE_TAG = "source_cov_seed7"
PILOT_TAG = "pilot_v3_seed7"
EVAL_UPDATES = [250, 500, 750, 1000, 1250, 1500]
STRATEGIES = list(cfg["acquisition"]["strategies"])

# Gate thresholds (locked from source_cov selection rule)
MIN_ASSESS_F1 = 0.226
MIN_CALIB_F1 = 0.366
MIN_RAW_DETS = 1000

def run_checked(cmd: list[str], step: str) -> None:
    print(f"\n=== [{step}] ===\n$ {' '.join(cmd)}", flush=True)
    try:
        proc = subprocess.run(cmd, check=False)
    except KeyboardInterrupt as exc:
        raise SystemExit(f"INTERRUPTED during {step}. Re-run this exact cell to resume from saved state.") from exc
    if proc.returncode != 0:
        raise SystemExit(
            f"FAILED [{step}] (exit {proc.returncode}). "
            "If Colab disconnected, reconnect T4 GPU and re-run this exact cell to resume."
        )

# --- 1) Source baseline training (resume if resume_state.pth exists, reuse if finished) ---
finished_runs = sorted(
    p for p in RUNS_ROOT.glob(f"*_{SOURCE_TAG}_s*")
    if (p / "checkpoint.pth").is_file()
    and (p / "checkpoint_u1500.pth").is_file()
    and (p / "train_summary.json").is_file()
)
interrupted_runs = sorted(
    p for p in RUNS_ROOT.glob(f"*_{SOURCE_TAG}_s*")
    if (p / "config.json").is_file() and (p / "resume_state.pth").is_file()
)

if finished_runs:
    seed7_run_dir = finished_runs[-1]
    print(f"Reusing finished source run: {seed7_run_dir}")
else:
    train_cmd = [
        sys.executable, "scripts/train_detector.py",
        "--role", "source_train",
        "--tag", SOURCE_TAG,
        "--set",
        f"project.seed={SEED}",
        "training.device=cuda",
        "training.updates=1500",
        "training.batch_size=2",
        "training.lr_head=0.0005",
        "training.lr_backbone=5e-05",
        "training.weight_decay=0.0001",
        "training.warmup_updates=50",
        "training.samples_per_epoch=64",
        "training.fraction_positive=0.5",
        "training.grad_clip=10.0",
        "training.log_every=20",
        "training.checkpoint_every=250",
        "training.num_workers=0",
        "training.replay_probability=0.0",
        "training.positive_crops=true",
        "training.positive_crop_jitter_px=128",
        "training.deterministic=true",
    ]
    if interrupted_runs:
        print(f"Resuming interrupted source run: {interrupted_runs[-1]}")
        train_cmd += ["--resume", str(interrupted_runs[-1])]
    run_checked(train_cmd, "train_source_seed7")

    finished_runs = sorted(
        p for p in RUNS_ROOT.glob(f"*_{SOURCE_TAG}_s*")
        if (p / "checkpoint.pth").is_file()
        and (p / "checkpoint_u1500.pth").is_file()
        and (p / "train_summary.json").is_file()
    )
    if not finished_runs:
        raise SystemExit(
            f"Source training exited without a completed run under {RUNS_ROOT}/*_{SOURCE_TAG}_s*. "
            "Check Drive mount / disconnect and re-run this cell."
        )
    seed7_run_dir = finished_runs[-1]

# --- 2) Source-only checkpoint selection (caches per-update predictions automatically) ---
sel_json = seed7_run_dir / "selection" / "selection.json"
need_select = True
if sel_json.is_file():
    existing_sel = json.loads(sel_json.read_text())
    need_select = not (existing_sel.get("complete") is True and existing_sel.get("selected") is not None)

if need_select:
    run_checked(
        [
            sys.executable, "scripts/select_source_checkpoint.py",
            "--run-dir", str(seed7_run_dir),
            "--eval-updates", *[str(u) for u in EVAL_UPDATES],
            "--device", "cuda",
        ],
        "select_source_checkpoint_seed7",
    )

selection = json.loads(sel_json.read_text())
if selection.get("complete") is not True or selection.get("selected") is None:
    raise SystemExit(f"Selection incomplete at {sel_json}. Re-run this cell to resume.")

sel_row = selection["selected"]
assess_f1 = float(sel_row["source_assess_f1"])
calib_f1 = float(sel_row["source_calib_f1"])
raw_dets = int(sel_row["source_assess_raw_detections"])
selected_update = int(sel_row["update"])
selected_ckpt = seed7_run_dir / f"checkpoint_u{selected_update}.pth"

print(
    f"\nSelected u{selected_update} ({selected_ckpt.name}): "
    f"assess_F1={assess_f1:.4f} (min {MIN_ASSESS_F1}), "
    f"calib_F1={calib_f1:.4f} (min {MIN_CALIB_F1}), "
    f"raw_dets={raw_dets} (min {MIN_RAW_DETS})"
)

# --- 3) Strict gate before pilot (NO retry with another seed) ---
failed = []
if assess_f1 < MIN_ASSESS_F1:
    failed.append(f"assess_F1 {assess_f1:.4f} < {MIN_ASSESS_F1}")
if calib_f1 < MIN_CALIB_F1:
    failed.append(f"calib_F1 {calib_f1:.4f} < {MIN_CALIB_F1}")
if raw_dets < MIN_RAW_DETS:
    failed.append(f"raw_dets {raw_dets} < {MIN_RAW_DETS}")
if failed:
    raise SystemExit(
        "STOPPING BEFORE PILOT: seed-7 checkpoint failed gate (" + "; ".join(failed) + "). "
        "Do NOT retry with another seed."
    )

# --- 4) Acquisition pilot (skip if complete, resume if partial) ---
def pilot_is_complete(run_dir: Path) -> bool:
    metrics_dir = run_dir / "metrics"
    needed = [
        run_dir / "comparison.csv",
        run_dir / "paired_comparisons.json",
        metrics_dir / "source_only.json",
        *[metrics_dir / f"{name}.json" for name in STRATEGIES],
    ]
    return all(p.is_file() for p in needed)

existing_pilots = sorted(
    p for p in EXPS_ROOT.glob(f"*_{PILOT_TAG}") if (p / "config.json").is_file()
)
if existing_pilots and pilot_is_complete(existing_pilots[-1]):
    print(f"\nPilot already complete: {existing_pilots[-1]} (skipping re-run).")
else:
    pilot_cmd = [
        sys.executable, "scripts/run_acquisition_experiment.py",
        "--checkpoint", str(selected_ckpt),
        "--tag", PILOT_TAG,
        "--device", "cuda",
        "--set", f"project.seed={SEED}",
    ]
    if existing_pilots:
        print(f"Resuming incomplete pilot run: {existing_pilots[-1]}")
        pilot_cmd += ["--resume", str(existing_pilots[-1])]
    run_checked(pilot_cmd, "pilot_v3_seed7")
    print("\nseed-7 source training, selection, and pilot finished cleanly.")
```

---

## 11. Conclusion

On the primary endpoint (**specimen-level MAE** on `target_assess`), `count_error` did **not** reduce counting error relative to `source_only` in either seed: seed `20261026` MAE was **`9.5`** `[4.30, 15.10]` vs `source_only` **`6.4`** `[3.30, 10.80]` (paired ΔMAE **`+3.10`** `[+0.10, +6.20]`), and seed `7` MAE was **`11.6`** `[5.70, 18.50]` vs `source_only` **`8.1`** `[2.50, 16.90]` (paired ΔMAE **`+3.50`** `[0.00, +7.30]`). Relative to `random`, `count_error` MAE was `9.5` vs `11.0` (exploratory paired ΔMAE `-1.50` `[-4.20, +0.90]`) in seed `20261026` and `11.6` vs `9.9` (`+1.70` `[-1.00, +4.90]`) in seed `7`.

Across the four pre-set falsification criteria (`docs/METHODOLOGY.md §9`), **Criterion 1** (`count_error` vs `random` with overlapping CIs) was **triggered in both seeds**, and **Criterion 4** (no adaptation branch improves on `source_only`) was **triggered on interval readings in both seeds** (meaning **no reliable improvement was shown**, not that improvement was ruled out) and on **MAE point estimates in seed `20261026`** (not triggered on MAE point estimates in seed `7`, where `learned_loss` reached `5.8` and `density` `6.9` vs `8.1`, with both paired 95% CIs spanning zero). **Criterion 2** was **not triggered** in either seed, and **Criterion 3** was **not applicable** in either seed because `count_error` did not improve MAE over `source_only`. Results come from two seeds on a small, single-origin, single-scanner development cohort that is **not fully blind** to prior pilot `target_assess` outputs, and support **no claim of statistical superiority or equivalence** for any acquisition strategy.

---

## 12. Final Submission Status

### 12.1 Software and Interface

- Streamlit app: `frontend/app.py`.
- Tabs: `Detections & count`, `Region selection`, `Strategy comparison`, `Evaluation results`, and `Results summary`.
- The app shows only artefacts that exist on disk. Missing items are reported instead of invented values.
- Inference modes:
  - `Fast preview`: stride 1024 px.
  - `Full accuracy`: configured stride 460 px.
- Switching inference mode clears the cached prediction.
- The app includes result figures and tables for strategy comparison, evaluation, and cross-run summary.

### 12.2 Inference Benchmark

Read-only benchmark on specimen `003`, CPU, tile size 512, batch size 4, score floor 0.01:

| Mode | Stride | Run time | Detections after NMS |
| --- | ---: | ---: | ---: |
| Full accuracy | 460 | 162.64 s | 95 |
| Fast preview | 1024 | 40.58 s | 26 |

Fast preview is about 4.0x faster. It is a preview only. It finds fewer detections because it skips parts of the specimen. Full accuracy remains available for final counts.

### 12.3 Tests and Readiness

- Automated tests: 124 passed, 5 skipped, 6 warnings (run without `MIDOG_DATA_ROOT` set in the shell).
- App tests pass when `MIDOG_DATA_ROOT` is set.
- Readiness gate: 17/17 checks passed (`outputs/logs/verify_readiness.log`, `outputs/logs/verify_readiness_fix.log`, `EXPERIMENTAL_READINESS_AUDIT.md`).
- No code changes were made for the benchmark.

## References

All references below were checked bibliographically, not reviewed in full.

1. Liu, E. et al. *A deep active learning framework for mitotic figure detection with minimal
   manual annotation and labelling.* Histopathology 87:536–547, 2025. doi:10.1111/his.15506
2. Tang, J. et al. *Open-Set Active Learning for Nucleus Detection From the Histopathological
   Images.* IEEE TMI 45(3):1062–1074, 2026. doi:10.1109/TMI.2025.3617073
3. Yoo, D., Kweon, I.S. *Learning Loss for Active Learning.* CVPR 2019, 93–102.
4. Aubreville, M. et al. *A comprehensive multi-domain dataset for mitotic figure detection.*
   Scientific Data 10:484, 2023. doi:10.1038/s41597-023-02327-4
5. de Souza, C. *Metric discordance under MIDOG++ domain shift.* J Pathol Inform 22:100705,
   2026. doi:10.1016/j.jpi.2026.100705
6. Xu, S., Dong, H., Zhang, C. *Exploiting Highly Inconsistent Image Regions for Active
   Semi-Supervised Crowd Counting.* IEEE SPL 33:1346–1350, 2026. doi:10.1109/LSP.2026.3676320
7. Yang, C., Huang, L., Crowley, E.J. *Plug and Play Active Learning for Object Detection.*
   CVPR 2024, 17784–17793.
8. MIDOG++ Author Correction. doi:10.1038/s41597-024-03548-x
