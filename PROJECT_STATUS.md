# Project Status

Last updated: 27 December 2026. Update this file at the end of every working session.

---

## Completed

### Phase 1 — research documents and environment audit
- Read the portable blueprint and the literature presentation in full.
- Audited the actual machine (not the historical Mac): Windows 11, i5-1155G7, 7.7 GiB RAM,
  Intel Iris Xe (no CUDA/MPS), Python 3.13.15, torch 2.7.0+cpu, `C:` 158 GB free,
  `D:` (project) 3.9 GB free. → `docs/ENVIRONMENT_AUDIT.md`
- Recommended and adopted: **train on Colab, develop/audit/evaluate locally.**

### Phase 2 — dataset audit (no images downloaded)
- Downloaded and verified the official manifest and annotation JSON.
- Built the full Figshare file/size inventory (506 files, **65.05 GiB**).
- Re-derived every published count from the files: 503 eligible specimens, 553 JSON image
  records, 50 JSON-only records (151–200) with **zero** annotations, 26,286 annotations,
  11,937 positive / 14,349 non-mitotic, 254 human / 249 canine.
- Verified the **xyxy** box convention and the category mapping.
- Verified the scanner alias `Hamammatsu XR` → `Hamamatsu XR` with explicit evidence.
- Measured the cohort download exactly: **55 specimens, 7.52 GiB**.
- → `docs/DATASET_AUDIT.md`, `data/metadata/audit.json`

### Phase 3 — cohort freeze
- Transcribed the blueprint's 55-specimen cohort and validated it against the manifest:
  all present, correct tumour, official-train only, disjoint roles, no historical pilot
  reuse. → `data/splits/cohort_v1.json` (digest `521a7466…`)
- Recorded domain confounding: melanoma is single-origin, single-scanner.

### Phase 4 — implementation
- Complete package `midogcx/` (data, models, selection, inference, adaptation, evaluation).
- RetinaNet label convention resolved from the installed torchvision source and verified:
  `num_classes=2` includes background, foreground label is **1**, only
  `cls_logits` is reinitialised from COCO and that is asserted key-by-key.
- Five acquisition strategies defined precisely; optional sixth (`scale_disagreement`) coded
  but excluded from the primary comparison.
- Equal-tissue-area budget enforcement with overshoot skipping.
- Out-of-fold error-predictor fitting by specimen, reporting OOF and in-sample quality
  side by side.
- Six scripts: inventory audit, dataset audit, cohort build, download, region prep, train,
  infer, experiment, smoke test.
- Streamlit interface with four tabs, driven only by artefacts that exist on disk.
- **98 automated tests passing.**

### Phase 5 — verification performed
- `python -m pytest tests/ -q` → **98 passed** (now 108, see Phase 6).
- `python scripts/smoke_test.py` → passes; exercises the whole pipeline on synthetic TIFFs.
- `python scripts/smoke_test.py --pretrained coco` → passes; confirms only the
  classification head is reinitialised.
- Streamlit app exercised through `streamlit.testing.v1.AppTest` → **no exceptions**.
- Measured CPU throughput: **2.4–2.8 s per update** (batch 1, 512×512, R50-FPN).

### Phase 6 — data acquired, then the final readiness gate

**Data now on disk.** 55/55 cohort specimens downloaded to `C:/midogpp_data` (7.6 GiB),
byte-verified; the 55th file needed one resume after a truncated transfer. Region
preparation then produced **2,395 regions** across 55 specimens:

| Role | Regions | Tissue (mm²) | Positives |
|---|---:|---:|---:|
| source_train | 745 | 5.910 | 25 |
| source_calib | 232 | 1.870 | 7 |
| source_assess | 455 | 3.766 | 19 |
| target_pool | 468 | 3.620 | 38 |
| target_assess | 495 | 4.054 | 44 |

Spacing resolved from TIFF tags for all 55 specimens. Normalisation mean
`[0.7953, 0.5890, 0.7460]`, std `[0.1145, 0.1550, 0.1049]`, computed from `source_train` only.

**Readiness gate: 17/17 checks passed** → full detail in `EXPERIMENTAL_READINESS_AUDIT.md`.

| Check | Measured result |
|---|---|
| pytest | **108 passed** (51.7 s); **115** after the baseline-gate fix below |
| synthetic end-to-end smoke test | **PASSED** (127.9 s) |
| frozen cohort | digest `521a7466…` matches file, roles yaml and expected composition |
| frozen region grid | 2,395 regions recomputed identically, nothing written |
| BatchNorm buffers | 159 buffers unchanged across sliding-window inference, region inference and per-region loss; train mode restored |
| five strategies | same 468-region pool; budget 0.724 mm² each; spread 0.000253 mm² vs one region 0.013561 mm² |
| checkpoint save/reload | 362 tensors identical, 170 trainable identical, provenance intact, no pretrained fetch |
| Colab notebook | 24 cells valid; frozen artefacts verified via `--check`, never regenerated |
| frozen artefacts | 5 files byte-identical before/after the pass |

**Two defects found and fixed by this gate:**
1. `load_cohort` never verified its own `payload_sha256`, so a modified split would have
   loaded silently. It now raises on mismatch (test added).
2. The Colab notebook both regenerated the frozen region grid and contained a literal `\n`
   in the baseline-gate command. `prepare_regions.py --check` was added; the notebook now
   verifies instead of rewriting, and the broken command was replaced.

**Throughput note.** Run-to-run CPU variance is about 2× (4.15 s/update earlier vs
7.72 s/update in this pass; whole-slide inference 19.5 s vs 39.4 s). Plan CPU budgets from
the slow end.

---

## Task tracker (all complete)

| # | Task | Blocked by |
|---|---|---|
| 1 | ~~Download the 55-specimen cohort~~ | **done** — 55/55 at `C:/midogpp_data` |
| 2 | ~~`prepare_regions.py` on real data~~ | **done** — 2,395 regions, grid verified |
| 3 | ~~Source detector training to a usable checkpoint~~ | **done** — positive-crop 1500-update run `20261221-143224_source_cov_s20261026`; `checkpoint_u1000.pth` frozen as the source baseline |
| 4 | ~~Threshold calibration + `source_only` control evaluated~~ | **done** — pilot_v3, threshold 0.80, `source_only` F1 0.439 |
| 5 | ~~Error-predictor fit on real regions (OOF report)~~ | **done** — pilot_v3 predictor report |
| 6 | ~~Five-strategy adaptation comparison~~ | **done** — pilot_v3, 10 `target_assess` specimens |
| 7 | ~~Second seed; paired/uncertainty analysis~~ | **done** — seed `7` (`20261223-224427_source_cov_seed7_s7`, `u500`, thr `0.81`; `20261223-230739_pilot_v3_seed7`). See [docs/SEED7_RESULTS.md](docs/SEED7_RESULTS.md) and [docs/REPORT.md](docs/REPORT.md) |
| 8 | Real figures and result tables in the interface | **done** — Streamlit tabs now show comparison tables, F1/MAE bar charts, paired-difference CIs, predictor quality and cross-run summary |

---

## Current blockers

**Blocker 1 — resolved.** The cohort lives on `C:/midogpp_data` (7.6 GiB), outside the
3.9 GB project drive, and is selected automatically through `MIDOG_DATA_ROOT`.

**Blocker 2 — resolved.** Download approved and completed; 55/55 files byte-verified.

**Blocker 3 — GPU for real training.** No CUDA device locally.
Measured CPU throughput (4.2–7.7 s/update at batch 1) makes a 500-update branch ≈ 35–65 min
and a full 6-branch run with 60 whole-slide inferences ≈ 10–16 hours of continuous laptop
CPU. Technically possible overnight, thermally risky, and far slower than Colab. A T4 Colab runtime works: the pilots and the three source-baseline runs ran there.

**Blocker 4 — resolved.** The positive-crop 1500-update baseline fixes the weak source
detector. Its selected checkpoint `u1000` reaches `source_calib` F1 0.468 and
`source_assess` F1 0.563, with 8,880 raw detections on `source_assess`. Both source-role
F1 scores are far above the previous best (0.316 and 0.176).

Nothing else is waiting on the local machine.

---

## Dataset status

| | |
|---|---|
| Metadata | downloaded, hashed, audited |
| Images on disk | **55/55 specimens**, 7.6 GiB at `C:/midogpp_data` |
| Region grid | frozen: 2,395 regions, verified reproducible |
| Cohort | frozen and validated (55 specimens, digest `521a7466…`) |
| Official test split | deliberately untouched |

## Model training status

Three real source-detector runs exist. The first is the 500-update baseline, trained on
Colab on 23 November 2026 and handed back as
`outputs/runs/source_baseline/checkpoint.pth` (145.7 MB). The second is the longer
4000-update baseline. The third is the positive-crop 1500-update baseline `source_cov`,
which supplies the frozen baseline for the acquisition experiment (see below).

| | |
|---|---|
| Updates | 500 in 382.4 s (0.76 s/update) |
| Role / regions | `source_train`, 745 regions, 20 specimens |
| Architecture | `retinanet_resnet50_fpn_v2`, 362 state tensors, 36.4 M params, 170 trainable |
| Config fingerprint | `778e4f9a6970900c…` — reproduces exactly from the shipped `base.yaml` |
| Effective settings | defaults, i.e. `batch_size=2`, 500 updates; **not** the runbook's `batch_size=4` |
| Provenance | normalisation identical to frozen `outputs/metadata/normalization.json`; detector config identical to `base.yaml`; strict `load_state_dict` passes with the head shape checked |
| Integrity | no NaN/Inf in any tensor; BatchNorm buffers are trained values, not initial ones |

Learning probe (not a metric): total detection loss on 3 held-out `source_assess` regions
(2 mitotic, 1 empty) is **0.456** for the trained weights versus **1.728** for a
random-initialised model of the same architecture — the weights carry real signal. Its
source-role scores (threshold locked on `source_calib`, scored on `source_assess`) are
F1 0.316 and 0.176 (see the table in the longer-baseline section below).

Everything reported about training before this run is either synthetic smoke-test execution
or a CPU throughput measurement.

### Longer source baseline — finished on Colab (21 December 2026)

Run `20261221-080353_source_baseline_long_s20261026`, 4000 updates on a T4 GPU at batch 2
(the same recipe as the 500-update baseline, only longer), checkpoint every 250 updates,
seed 20261026, config fingerprint `f6090531…`. Training took 2000.7 s (0.50 s/update),
final loss 0.0062. The full run is on Drive at
`MyDrive/midogcx_project/outputs/runs/20261221-080353_source_baseline_long_s20261026`.

The training length was chosen by `scripts/select_source_checkpoint.py` on source slides
only (`target_assess` was never read). It locks the threshold on `source_calib` and scores
`source_assess` at 1000, 2000, 3000 and 4000 updates. Among checkpoints within 0.01 F1 of
the best, the one with the fewest updates wins.

| Checkpoint | Threshold | source_calib F1 | source_assess F1 | source_assess TP / FP / FN | source_assess MAE |
|---|---:|---:|---:|---|---:|
| 1000 | 0.77 | 0.256 | 0.062 | 2 / 5 / 55 | 6.25 |
| 2000 | 0.23 | 0.222 | 0.062 | 2 / 5 / 55 | 6.50 |
| **3000 (selected)** | **0.06** | **0.216** | **0.118** | **4 / 7 / 53** | **6.00** |
| 4000 | 0.09 | 0.121 | 0.063 | 2 / 4 / 55 | 6.375 |
| 500 (original baseline) | 0.51 | 0.316 | 0.176 | 6 / 5 / 51 | 5.75 |

The selected checkpoint is update 3000: it is the only one within 0.01 F1 of the best
`source_assess` F1 (0.118). **Longer training did not fix the weak source detector.** The
best longer-run checkpoint is below the 500-update baseline on both source roles (F1 0.118
vs 0.176 on `source_assess`, 0.216 vs 0.316 on `source_calib`). The source detector stays
the limiting factor for the acquisition experiment.

The Drive run folder lists four files named `resume_state.pth` (about 1.16 GB in total)
from intermediate saves. The finished run wrote `train_summary.json`; these four files are
not needed for resume and can be deleted.

### Positive-crop source baseline — finished on Colab (21 December 2026)

**Deliberate departure from the grid-region training design.** The frozen 2,395-region
grid stays unchanged for evaluation, calibration, the acquisition candidate pool and the
area budget. Only source-detector training changes: the 745 `source_train` grid regions
are joined by 178 positive-centred 512x512 crops, one per `source_train` mitosis. Each
crop gets a random +/-128 px offset at sampling time, kept inside the image and kept so
the trigger box stays inside the crop. No target slide or label is used.

| Check | Result |
|---|---|
| Mitoses inside grid training regions | 25 / 178 (24 regions) |
| Mitoses covered by positive crops | **178 / 178** |
| Positive crops / crops on slides | 178 crops on 19 slides; 1-4 positive boxes per crop |
| Training items | 923 = 745 grid regions + 178 crops; 202 positive items |
| Crop geometry check | 0 crops without a positive, 0 jitter-bound violations, 0 trigger boxes outside |
| Tissue fraction, positive crops | mean 0.370, median 0.374, 87.6% below 0.5 |
| Tissue fraction, 745 grid regions | mean 0.610, median 0.578, 0% below 0.5 |
| Sampler simulation, 1500 updates | 84.3% of batches have a positive item (old 77.7%); 164/202 positive items seen by update 250, 196/202 by 500, 202/202 by 1500 |

The tissue gap is clear (mean difference 0.240, median 0.204). The check proposes
low-tissue negative crops (512x512, tissue fraction below 0.5, no positive) in a later
run; 2,103 skipped grid cells with some tissue and no positive are available. They are
not added in this run.

Success criteria are fixed before training. The selected checkpoint must reach
`source_assess` F1 >= 0.226 and `source_calib` F1 >= 0.366 (0.05 above the previous best
0.176 and 0.316), with at least 1000 raw detections on `source_assess` at the inference
score floor 0.01. Selection reports AP on `source_assess` and pooled
`source_calib`+`source_assess`, as well as locked-threshold F1. Run tag `source_cov`:
1500 updates, checkpoints every 250 updates, all six checkpoints scored on source slides
only; `target_assess` is never read. Pre-training check output:
`outputs/checks/positive_crops_check.json`.

#### Result

Run `20261221-143224_source_cov_s20261026` finished on Colab (1500 updates, seed
20261026). Results are on Drive at
`MyDrive/midogcx_project/outputs/runs/20261221-143224_source_cov_s20261026/selection/selection.json`
and `selection.csv`; `complete: true` and `target_roles_used: []`.

**Frozen source baseline for the acquisition experiment:**
`outputs/runs/20261221-143224_source_cov_s20261026/checkpoint_u1000.pth`.
This checkpoint is fixed as the source baseline, was chosen on source slides only
(`source_calib` threshold lock, `source_assess` selection; `target_assess` never read),
and **may not be replaced after seeing target results**.

The selection used only source slides. It locked the threshold on `source_calib` and
scored `source_assess`. All three pre-set criteria pass for `u1000`
(`selected_meets_all: true`):

| Criterion | Required | `u1000` result |
|---|---:|---:|
| `source_assess` F1 | >= 0.226 | **0.563** |
| `source_calib` F1 | >= 0.366 | **0.468** |
| `source_assess` raw detections (score floor 0.01) | >= 1,000 | **8,880** |

Locked threshold `0.80`; `source_assess` P 0.692, R 0.474 (27 TP, 12 FP, 30 FN),
AP 0.536, MAE 2.50, bias -2.25; pooled `source_calib`+`source_assess` F1 0.531,
AP 0.463.

| Update | Threshold | `source_calib` F1 | `source_calib` AP | `source_assess` F1 | `source_assess` P / R | `source_assess` AP | Raw detections | Pooled F1 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 250 | 0.68 | 0.500 | 0.376 | 0.495 | 0.519 / 0.474 | 0.442 | 184,320 | 0.497 |
| 500 | 0.55 | 0.471 | 0.340 | 0.509 | 0.551 / 0.474 | 0.484 | 68,843 | 0.497 |
| 750 | 0.79 | 0.439 | 0.331 | 0.375 | 0.652 / 0.263 | 0.462 | 20,115 | 0.397 |
| **1000** | **0.80** | **0.468** | **0.370** | **0.563** | **0.692 / 0.474** | **0.536** | **8,880** | **0.531** |
| 1250 | 0.76 | 0.465 | 0.326 | 0.432 | 0.613 / 0.333 | 0.499 | 17,864 | 0.443 |
| 1500 | 0.81 | 0.419 | 0.331 | 0.419 | 0.621 / 0.316 | 0.474 | 17,094 | 0.419 |

`u1000` is the only checkpoint within 0.01 of the best `source_assess` F1
(`near_best_updates: [1000]`). It has the best threshold-free `source_assess` AP and
the best pooled F1 and AP. Recall and AP fall after 1000 updates.

## Experiment status

**Frozen source baseline for seed `20261026` only:**
`outputs/runs/20261221-143224_source_cov_s20261026/checkpoint_u1000.pth`.
This checkpoint is fixed **for seed `20261026` only** (seed `7` uses its own source-selected checkpoint, `20261223-224427_source_cov_seed7_s7/checkpoint_u500.pth`). It was chosen on source slides only (`source_calib` threshold lock, `source_assess` selection; `target_assess` never read). Do not replace it after seeing target results.

**Summary across both seeds (no pooling or averaging):**
No acquisition strategy reliably improved over `source_only` across the two seeds (no paired ΔF1 95% CI excluded `0`, and no paired ΔMAE 95% CI lay strictly below `0` in either seed). Method rankings changed between seeds: for example, `uncertainty` had the highest F1 in seed `20261026` (`0.475`, MAE `8.4`) and the lowest in seed `7` (`0.310`, MAE `12.4`), while `learned_loss` moved from second-lowest in seed `20261026` (`0.374`, MAE `11.0`) to highest in seed `7` (`0.451`, MAE `5.8`). Full synthesis: [docs/REPORT.md](docs/REPORT.md).

### Seed-7 replication (`pilot_v3_seed7`) — finished on Colab (27 December 2026)

Source run `20261223-224427_source_cov_seed7_s7` (selected `checkpoint_u500.pth`, `source_assess` F1 `0.4898`, `source_calib` F1 `0.5490`, `raw_dets = 84,288`), pilot `outputs/experiments/20261223-230739_pilot_v3_seed7` (resumed once after interruption), 10 `target_assess` specimens (`162` GT), T4 GPU, config fingerprint `a7ba55d0…`, threshold `0.81` locked on `source_calib` (pooled F1, search `0.05–0.99`). Full breakdown: [docs/SEED7_RESULTS.md](docs/SEED7_RESULTS.md) and [docs/REPORT.md](docs/REPORT.md).

| Method | Precision | Recall | F1 | TP | FP | FN | MAE | Bias | MAE 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| learned_loss | 0.577 | 0.370 | 0.451 | 60 | 44 | 102 | 5.8 | −5.8 | [3.30, 8.30] |
| density | 0.516 | 0.296 | 0.376 | 48 | 45 | 114 | 6.9 | −6.9 | [3.40, 10.70] |
| random | 0.619 | 0.241 | 0.347 | 39 | 24 | 123 | 9.9 | −9.9 | [5.10, 14.80] |
| count_error | 0.783 | 0.222 | 0.346 | 36 | 10 | 126 | 11.6 | −11.6 | [5.70, 18.50] |
| source_only | 0.293 | 0.346 | 0.317 | 56 | 135 | 106 | 8.1 | +2.9 | [2.50, 16.90] |
| uncertainty | 0.816 | 0.191 | 0.310 | 31 | 7 | 131 | 12.4 | −12.4 | [6.30, 19.30] |

Paired differences vs `source_only` (10 specimens, 95% CI, 1,000 resamples):

| Method | ΔF1 vs `source_only` | ΔMAE vs `source_only` |
|---|---:|---:|
| random | +0.0216 [−0.1572, +0.1776] | +1.80 [−4.00, +7.10] |
| uncertainty | −0.0369 [−0.1369, +0.0711] | +4.30 [+0.40, +8.20] |
| density | +0.0803 [−0.0304, +0.1988] | −1.20 [−7.30, +3.40] |
| learned_loss | +0.1366 [−0.0186, +0.2789] | −2.30 [−11.20, +3.50] |
| count_error | −0.0149 [−0.1343, +0.0866] | +3.50 [0.00, +7.30] |

Error-predictor report (5-fold grouped CV, 687 regions, 12 specimens):
`count_error` target OOF MAE `0.0626`, OOF Spearman `0.1106` (in-sample MAE `0.0448`,
Spearman `0.2988`); `learned_loss` target OOF MAE `3.1495`, OOF Spearman `0.3174`
(in-sample MAE `2.3918`, Spearman `0.5036`).

### Count-error pilot v3 — finished on Colab (22 December 2026)

Canonical run: `outputs/experiments/20261221-192826_pilot_v3` (Drive `midogcx_project/outputs/experiments/20261221-192826_pilot_v3`).
Drive `midogcx_results/20261221-192826_pilot_v3` is a **backup copy** (no checkpoints).
10 `target_assess` specimens, T4 GPU, config fingerprint `f6090531…`,
checkpoint `checkpoint_u1000.pth` (frozen source baseline for seed `20261026` only),
threshold 0.80 chosen on `source_calib` (pooled F1, search 0.05–0.99). All six methods,
the paired comparisons and the predictor report are complete. See [docs/REPORT.md](docs/REPORT.md).

| Method | Precision | Recall | F1 | TP | FP | FN | MAE | Bias | MAE 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| uncertainty | 0.731 | 0.352 | **0.475** | 57 | 21 | 105 | 8.4 | −8.4 | [3.2, 15.0] |
| count_error | 0.776 | 0.321 | 0.454 | 52 | 15 | 110 | 9.5 | −9.5 | [4.3, 15.1] |
| density | 0.891 | 0.302 | 0.452 | 49 | 6 | 113 | 10.7 | −10.7 | [4.8, 17.6] |
| source_only | 0.526 | 0.377 | 0.439 | 61 | 55 | 101 | 6.4 | −4.6 | [3.3, 10.8] |
| learned_loss | 0.769 | 0.247 | 0.374 | 40 | 12 | 122 | 11.0 | −11.0 | [5.9, 16.3] |
| random | 0.750 | 0.241 | 0.364 | 39 | 13 | 123 | 11.0 | −11.0 | [4.8, 18.8] |

Paired differences vs `source_only` (10 specimens, 95% CI):

| Method | ΔF1 vs `source_only` | ΔMAE vs `source_only` |
|---|---:|---:|
| uncertainty | +0.118 [−0.014, 0.269] | +2.0 [−0.9, 4.7] |
| density | +0.104 [−0.051, 0.278] | +4.3 [1.0, 7.7] |
| count_error | +0.099 [−0.048, 0.259] | +3.1 [0.1, 6.2] |
| learned_loss | −0.036 [−0.112, 0.042] | +4.6 [1.5, 8.0] |
| random | −0.002 [−0.161, 0.175] | +4.6 [1.1, 8.6] |

Error-predictor report (5-fold grouped CV, 687 regions, 12 specimens):
`count_error` target OOF MAE 0.050, OOF Spearman 0.234 (in-sample MAE 0.035,
Spearman 0.309); `learned_loss` target OOF MAE 1.833, OOF Spearman 0.399
(in-sample MAE 1.359, Spearman 0.464). Targets use out-of-sample predictions from a
source detector that never saw these specimens in fitting.

### Count-error pilot v2 — finished on Colab (20 December 2026)

Run `20261219-193250_pilot_v2`, 10 `target_assess` specimens, T4 GPU, config
fingerprint `f6090531…`, threshold 0.51 chosen on `source_calib` (search 0.05–0.99).
The run was stopped mid-way and resumed with `--resume`; all five branches, the
`source_only` control and the paired statistics are complete and archived to Drive
`midogcx_results/20261219-193250_pilot_v2` (no checkpoints in the archive).

| Method | F1 | MAE | Bias | ΔF1 vs source_only (95% CI) |
|---|---:|---:|---:|---|
| learned_loss | 0.361 | 9.7 | −9.7 | +0.281 [0.151, 0.417] |
| count_error | 0.332 | 10.7 | −10.7 | +0.229 [0.102, 0.375] |
| uncertainty | 0.234 | 10.2 | −10.2 | +0.110 [0.029, 0.227] |
| density | 0.225 | 8.7 | −7.5 | +0.111 [0.053, 0.173] |
| source_only | 0.167 | 12.0 | −12.0 | — |
| random | 0.059 | 15.4 | −15.4 | −0.059 [−0.141, 0.000] |

All 12 output checks passed (six methods, threshold range, calibration predictions,
OOF + in-sample predictor report, top-20 ranking overlap, five selections, six metric
files with per-specimen rows and CIs, six prediction files, five paired comparisons,
no NaN, archive without checkpoints).

Earlier pilot `20261124-220803_pilot` (threshold 0.51): learned_loss 0.350, count_error
0.319, uncertainty 0.244, density 0.164, source_only 0.167, random 0.091. The order of
the top two methods is the same; random drops and density rises in the new run.

## Baseline-gate fix (9 November 2026)

The first Cell 16 run crashed before evaluating anything:

```
TypeError: HistGradientBoostingRegressor.__init__() got an unexpected keyword argument 'n_splits'
```

`configs/base.yaml` keeps `n_splits` inside `acquisition.error_predictor`, and that whole
block was forwarded as estimator hyperparameters, so `n_splits` reached sklearn. Fixed at
two layers: `split_cv_params()` separates the CV key from the hyperparameters (used by
`fit_predictors` for **both** predictors), and `RegionRegressor._new_model()` strips CV keys
as defence in depth while still rejecting genuinely unknown parameters instead of ignoring
them. The effective fold count is now recorded (`n_splits`, `n_groups`) because `GroupKFold`
caps the fold count at the number of specimens.

Seven regression tests were added in `tests/test_error_predictor.py`, including one that
fits with the **shipped** config block, which is the case that actually failed.

## Readiness gate

`python scripts/verify_readiness.py` → **17/17 passed**, frozen artefacts byte-identical
afterwards. The gate clears compute allocation; it produces no scientific result.
See `EXPERIMENTAL_READINESS_AUDIT.md`.

---

## Important decisions

1. **Package, not flat folders.** All logic in `midogcx/`, so tests import the real code and
   Colab installs one directory. The brief allowed restructuring.
2. **Non-overlapping 512×512 region grid.** Makes "unique annotated tissue area" exactly
   additive, removing an entire class of double-counting error from the budget comparison.
3. **Error-predictor supervision from `source_calib` + `source_assess`.** These specimens
   never entered source-detector fitting, so predictor features are out-of-sample. Training
   k cross-fitted detectors was rejected as unaffordable within the timeline; the trade-off
   is recorded rather than hidden.
4. **Empty-case metrics return 0.0, not the official epsilon value.** The official formula
   scores an all-empty specimen F1 = 1.0, which would reward a detector for emitting
   nothing. Pooled aggregates are numerically unaffected.
5. **Greedy global-nearest matching.** Deterministic and one-to-one; not proven identical to
   `evalutils` on crowded ambiguous cases. Documented in `docs/EVALUATION_PROTOCOL.md`.
6. **Low inference score floor (0.01), thresholds applied offline.** Lets threshold
   selection and re-evaluation run without repeating inference.
7. **No `strict=False` checkpoint loading.** Shape-mismatched tensors are filtered and the
   skip list is asserted, so an uninitialised head cannot masquerade as pretrained.
8. **Frozen artefacts are self-verifying.** `load_cohort` recomputes `payload_sha256` and
   refuses a modified split; `prepare_regions.py --check` recomputes the grid and refuses a
   non-reproducible one. A remote runtime can verify but never rewrite either.
9. **Verification is a script, not a checklist.** `scripts/verify_readiness.py` re-runs all
   seven gates and exits non-zero on failure, so the audit is reproducible rather than a
   claim in a document.
10. **Cross-validation settings never reach an estimator.** `n_splits` configures
    `GroupKFold` and is stripped from the predictor parameter block before any sklearn
    constructor sees it, so a config edit cannot crash the baseline gate.
11. **The adaptation trainer's log wording is generic, not a data claim.** Its
    `N target + M source regions` line names argument slots, not cohort roles. The
    authoritative record is `meta.role` in the checkpoint and `n_target_regions` in
    `train_summary.json`.

---

## Exact commands to resume

```bash
cd D:/projects/Mitotic-Count-Error-Detection

# 0. sanity: code and tests (no data needed)
python -m pytest tests/ -q
python scripts/smoke_test.py

# 1. data is already in place; verify it rather than re-derive it
export MIDOG_DATA_ROOT="C:/midogpp_data"
python scripts/build_cohort.py --check
python scripts/prepare_regions.py --check

# 2. full readiness gate (17 checks, ~10 min; add --skip-regions to skip the grid recheck)
python scripts/verify_readiness.py

# 3. source detector (on Colab; see notebooks/colab_pipeline.ipynb)
python scripts/train_detector.py --tag source_baseline --set training.device=cuda

# 4. acquisition experiment (frozen source baseline)
python scripts/run_acquisition_experiment.py \
    --checkpoint outputs/runs/20261221-143224_source_cov_s20261026/checkpoint_u1000.pth \
    --tag pilot --device cuda

# 5. interface
streamlit run frontend/app.py
```
