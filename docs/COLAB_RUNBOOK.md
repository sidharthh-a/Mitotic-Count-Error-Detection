# Colab runbook — source baseline training

Exact steps to train the source-domain detector on a fresh Colab runtime. Everything runs
from the repository's own scripts; the notebook is a driver, not a second implementation.

Verified locally before writing this: 108 tests pass, the synthetic smoke test passes, and
`scripts/verify_readiness.py` reports **17/17 checks passed**.

---

## 0. What must be on Google Drive first

| Path on Drive | Contents | Size |
|---|---|---|
| `MyDrive/midogcx_project/` | this repository (code, configs, metadata, frozen splits) | ~9 MB |
| `MyDrive/midogpp_data/` | the 55 cohort TIFFs, named `003.tiff` … `553.tiff` | ~7.6 GB |

Prepare the project archive on Windows (run in PowerShell or Git Bash):

```powershell
cd D:\projects\Mitotic-Count-Error-Detection
Compress-Archive -Path * -DestinationPath "$env:USERPROFILE\Desktop\midogcx_project.zip" -Force
```

Upload that zip to Drive, then unzip it in Drive so the layout is
`MyDrive/midogcx_project/scripts/...`, `MyDrive/midogcx_project/midogcx/...`.

For the images, upload the folder `C:\midogpp_data` to Drive as `midogpp_data`.
Cell 5 copies them to `/content/midogpp_data` once per session and reads from there: a
region crop still decodes the whole ~145 MiB TIFF, so a 500-update run touches ~140 GiB,
which Drive's FUSE mount cannot serve in reasonable time. If the Drive copy is incomplete,
nothing is staged and cell 10 downloads straight to the local disk instead. If uploading
7.6 GB is impractical, skip it and let cell 9 download directly on Colab (it verifies every
file byte-for-byte and resumes partial transfers).

**Drive quota check:** ~7.6 GB images + ~9 MB code + checkpoints (~150 MB each) + results.
Confirm you have ≥ 10 GB free before starting.

---

## 1. Start the runtime

1. Open <https://colab.research.google.com> → **New notebook**.
2. **Runtime → Change runtime type → T4 GPU → Save.**
3. Upload `notebooks/colab_pipeline.ipynb` (File → Upload notebook), or open it from Drive.

---

## 2. Run the cells in order

The notebook never demands a GPU (it selects CUDA when present and falls back to CPU with a
printed cost warning), and refuses to touch the frozen artefacts.

Cell numbers below are the notebook's own positions (1-based, markdown headers included).

**Runtime > Run all works end to end.** The notebook selects CUDA when present and falls
back to CPU with a printed cost warning, reuses an existing baseline checkpoint instead of
retraining it, and reuses a finished baseline gate. Expect ~1.5 h on a T4 and ~7–8 h on CPU,
where the same steps are only slower, not different.

Every script is launched through one helper (`run_step`) that streams the script's stdout but
captures its stderr: if a step fails, its own traceback is printed after a
`!!! step failed (exit N)` line. That block — not the surrounding `CalledProcessError` — is
the error to read. Cell 15 also loads the chosen checkpoint before the gate and cell 17
prints the free space results are written to, so a torn checkpoint or a full results disk
fails in seconds with a named file instead of after an hour of inference.

| Cell | What it does | Expected output | Gate |
|---|---|---|---|
| 2 | GPU identity | `Tesla T4, 15360 MiB` | GPU present |
| 3 | install only missing deps, pick `DEVICE` | `DEVICE = cuda` (or `cpu` + cost warning) | warns on CPU, does not stop |
| 5 | mount Drive, stage specimens to local disk, set `MIDOG_DATA_ROOT` | project, 55 tiff, free space | `midogcx_project` found |
| 6 | `pytest tests/ -q` | `117 passed` | **stop if any fail** |
| 8 | `build_cohort.py --check` | `cohort verified unchanged (…)` | **stop if it errors** |
| 9 | `download_specimens.py --dry-run` | per-file sizes, "can hold" | advisement only |
| 10 | `download_specimens.py` | `already present` × 55, or downloads | skip if images are on Drive |
| 12 | `prepare_regions.py --check` | `2,395 regions, 55 specimens … nothing written` | **stop if it errors** |
| 14 | train the source baseline | loss trace every 20 updates | see §3 |
| 15 | select the newest checkpoint | prints `using: outputs/runs/…/checkpoint.pth` | checkpoint exists |

Cell 17 is the baseline gate: it evaluates the unadapted control and prints the P/R/F1 /
TP/FP/FN/MAE table. Review that table before cell 18 spends time on the five adaptation
branches — an unadapted control that detects nothing makes the comparison uninterpretable.

If `--check` fails, **do not** re-run `prepare_regions.py` without `--check` on Colab. The
frozen grid on Drive would then differ from the one every budget and selection was computed
against. Stop and report the mismatch instead.

---

## 3. The training command itself

Cell 14 runs exactly this:

```bash
python scripts/train_detector.py --tag source_baseline \
    --set training.device=cuda training.batch_size=4 training.updates=500
```

`--set` accepts several `key=value` pairs in one flag. Useful overrides:

| Override | Why |
|---|---|
| `training.updates=200` | first, cheap throughput probe |
| `training.batch_size=2` | if the T4 runs out of memory at 4 |
| `training.checkpoint_every=100` | survival points across disconnects |
| `project.seed=7` | independent replicate (report separately) |

To run the same thing from a plain Colab terminal cell instead of the notebook:

```python
!cd /content/drive/MyDrive/midogcx_project && \
 MIDOG_DATA_ROOT=/content/drive/MyDrive/midogpp_data \
 python scripts/train_detector.py --tag source_baseline \
   --set training.device=cuda training.batch_size=4 training.updates=500
```

### What to record from this run

`outputs/runs/<run>/train_summary.json` contains:

- `updates` actually completed,
- `elapsed_s` and `seconds_per_update` (**measured**, not estimated),
- `final_loss` and the full `loss_trace`,
- `train_config` (every knob that was in force),
- `checkpoint` path.

`outputs/runs/<run>/checkpoint.pth` carries its own architecture, normalisation statistics
and update count, so the acquisition experiment can reload it without any side channel.

**Do not report the loss trace as accuracy.** It shows training ran; detection quality is
unknown until the baseline gate evaluates on specimens.

### Rough runtime expectation (to be replaced by the measured value)

A T4 typically lands around 0.3–0.6 s/update for RetinaNet-R50-FPN at 512², batch 4, so 500
updates should take a few minutes. This is an expectation, not a measurement — the number to
quote is `seconds_per_update` from `train_summary.json`.

---

## 4. Persist the results

Cell 23 copies the experiment directory's small artefacts (JSON/CSV/pickles) to Drive and
skips checkpoints. For the baseline alone, copy the run directory:

```python
!cp -r /content/drive/MyDrive/midogcx_project/outputs/runs /content/drive/MyDrive/midogcx_results/
```

Checkpoints are ~150 MB each; results JSON/CSV are kilobytes.

---

## 5. Failure modes and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `CUDA not available` assertion | CPU runtime selected | Runtime → Change runtime type → T4 GPU |
| `Invalid device string: 'cuda training.batch_size=4 …'` | several `--set key=value` tokens joined into one argv item, so argparse stores the whole string as one value | pass each override as its own argument; the notebook's `train_command()` helper does this |
| `stale or partial project copy` from cell 5 | the Drive copy differs from this repository (a changed, missing or leftover file) | the message lists the offending files; re-upload the repository, then re-run cell 5. Regenerate the manifest first if the repository itself changed: `python scripts/write_notebook_manifest.py` |
| `TypeError: HistGradientBoostingRegressor.__init__() got an unexpected keyword argument 'n_splits'` | the Drive copy of `midogcx/` predates the CV-split fix, so the config block's `n_splits` reaches sklearn | prevented by cell 5's manifest check; if it still appears, the cell was skipped — re-upload `midogcx/`, `scripts/`, `configs/` and `tests/`, then re-run from cell 5 |
| `CUDA out of memory` at batch 4 | T4 memory limit | the notebook retries once at batch 2 automatically; a manual run needs `training.batch_size=2` |
| `pid ... CUDA out of memory` | batch too large | `training.batch_size=2` |
| Training crawls (many s/update) | reading TIFFs over Drive | `cp -r` the needed files to `/content/`, point `MIDOG_DATA_ROOT` there |
| Runtime disconnected mid-training | Colab session limit | everything is on Drive. **Training cannot be resumed** — no optimizer state is saved — so re-run cell 13 from scratch, with `training.checkpoint_every=100` as survival points, not as resume points |
| `cohort failed its integrity check` | cohort file edited or corrupted | stop; restore the frozen file, do not rebuild |
| `frozen artefact mismatch` | region grid not reproducible | stop; report which column differed |
| pytest failures on Colab | environment differs from local | stop before training; fix the environment, not the tests |

---

## 6. Rules that apply to every Colab run

1. **Never** regenerate the frozen cohort or the frozen region grid on a remote runtime.
   Verify with `--check`.
2. **Never** tune anything on `target_assess`. Threshold selection uses `source_calib` only.
3. **Never** present smoke-test numbers, synthetic numbers or the blueprint's historical
   pilot numbers as results of this study.
4. Report counting MAE **together with** precision, recall, F1 and raw FP/FN — count error
   can look small while false positives and false negatives cancel.
5. Every claim must trace to a saved artefact in `outputs/`, not to a log line.

---

## 7. After the baseline trains

1. Persist the checkpoint and `train_summary.json` to Drive.
2. Run the baseline gate (notebook cell 17):

   ```bash
   python scripts/run_acquisition_experiment.py --checkpoint {SOURCE_CKPT} \
       --tag baseline_gate --device cuda --stop-after-control
   ```

   This evaluates the **unadapted** detector on the 10 melanoma assessment specimens and
   stops. If precision/recall/F1 are near zero there, the acquisition comparison cannot be
   interpreted — fix the baseline first.
3. Only if the gate is sane, run the full experiment (cell 18) and update
   `PROJECT_STATUS.md` with the measured values.

### Re-running the gate (cell 17) after the predictor fix

The first Cell 16 attempt failed with
`HistGradientBoostingRegressor.__init__() got an unexpected keyword argument 'n_splits'`.
That is fixed in `midogcx/models/error_predictor.py`, `midogcx/acquisition.py` and
`scripts/run_acquisition_experiment.py`. Cell 5 verifies every file the run depends on against a
sha256 manifest — `scripts/write_notebook_manifest.py` rebuilds that manifest — so a stale
Drive copy is named, file by file, before training starts. `scripts/verify_readiness.py` runs
that manifest's `--check` on every pass, so drift is caught locally instead of in Colab; a code
change needs `python scripts/write_notebook_manifest.py`, a documentation change does not
(`docs/` and the top-level `*.md` are not part of the manifest).

1. Copy the fixed `midogcx/`, `scripts/` and `configs/` from the project archive over the
   copy on Drive (no data or checkpoint needs to move).
2. In Colab, re-run cell 6 (`pytest -q`, expect **117 passed**). If this fails, stop: the
   Drive copy is not the fixed code.
3. Re-run cell 15 to set `SOURCE_CKPT`, then cell 17. The exact command is:

```python
!python scripts/run_acquisition_experiment.py --checkpoint {SOURCE_CKPT} --tag baseline_gate --device cuda --stop-after-control
```

Run it from the project directory (cell 5 already `chdir`s there). Keep it on one line — a
`!` command with a backslash continuation does not work in IPython. Expect a
`predictor_report.json` with `n_splits`, `regressor_params` and out-of-fold scores, then the
`source_only` metrics table.

---

## 8. Re-run the pilot with the 0.05 threshold floor (pilot_v2)

The first pilot locked its threshold at 0.51 because the search started at 0.50, and it did
not save `calibration_predictions.json`. Commit `4094ce0` lowered the floor to 0.05 and
saves the calibration predictions. The pilot results in
`outputs/experiments/20261124-220803_pilot` are therefore from the old floor. Keep them and
run a second pilot with a new tag; the new run also gets a new baseline gate tag.

The source checkpoint is already trained and verified, so **no detector training is needed**.
Only the acquisition experiment runs (source_only control + five 500-update branches).

### Upload first

Copy the current repo over the Drive copy (`midogcx_project/`), at least:
`midogcx/`, `scripts/`, `configs/`, `tests/`, `outputs/metadata/normalization.json`,
`data/metadata/`, `data/splits/`. Cell 5 checks the manifest and stops on any difference.
A doc or notebook edit does not change the manifest, so `write_notebook_manifest.py` is
not needed for this rerun. Upload `notebooks/colab_pipeline.ipynb` too, to get the new
cell 17 and cell 18.

### Notebook settings

- Runtime: **T4 GPU** (cell 2 shows the GPU name; cell 3 picks `DEVICE = cuda`).
- Cell 14: leave `RETRAIN_BASELINE = False`; cell 15 reuses
  `outputs/runs/source_baseline/checkpoint.pth`.
- Cell 17: `GATE_TAG = "baseline_gate_v2"` (new gate with the 0.05 floor).
- Cell 18: `PILOT_TAG = "pilot_v2"`. The cell checks for a GPU first and stops
  before starting if none is attached. It prints the threshold search range and
  stops if the floor is not 0.05. It passes `--resume`, so a re-run continues the
  newest `pilot_v2` run from its last finished step.
- Cell 21: not part of this run. It is prepared for the second seed; see §9.
- Cell 23: copies the new run to Drive `midogcx_results/` and skips checkpoints.

**Runtime > Run all** works. Cell 17 skips only when a gate with the *new* tag already
exists. Cell 18 resumes the newest `pilot_v2` run: finished steps (threshold,
predictors, selections, `source_only`, finished branches) are reused, and only the
unfinished branch is redone. The old `pilot` and old gate do not block them. To start
a fresh `pilot_v2` run, delete the old `*_pilot_v2` directory or run the script
without `--resume`.

### Exact command (if run from a Colab terminal cell instead)

```bash
cd /content/drive/MyDrive/midogcx_project && MIDOG_DATA_ROOT=/content/midogpp_data python scripts/run_acquisition_experiment.py --checkpoint outputs/runs/source_baseline/checkpoint.pth --tag pilot_v2 --device cuda
```

Keep it on one line. To override the floor explicitly (same value as `base.yaml`), add
`--set evaluation.threshold_search.start=0.05` as separate argv items; do not put several
`--set key=value` tokens in one string.

Expected cost: the pilot took about 40 min on a T4 (five branches at ~4.5 s/update plus
inference); expect a similar time.

### What to check when it finishes

1. `outputs/experiments/<timestamp>_pilot_v2/` exists and has `comparison.csv`,
   `threshold.json`, `calibration_predictions.json`, `predictor_report.json`,
   `ranking_overlap.json`, `paired_comparisons.json` and `metrics/` with six method files.
2. `config.json` has `config.fingerprint` matching the shipped `base.yaml`, and
   `config.evaluation.threshold_search.start` is `0.05`.
3. `threshold.json`: `search_range` starts at `0.05`. Is `best_threshold` now **above** 0.05
   (interior of the grid) rather than pinned at the floor? Check precision and recall at
   that threshold. If it is pinned at 0.05, the search is still too narrow; do not report it
   as a result.
4. `calibration_predictions.json` exists. This makes the sweep reproducible offline.
5. Six methods in `comparison.csv`, same 10 `target_assess` specimens, each with F1, MAE,
   signed bias and MAE CI. All gains are computed against `source_only` at the **same**
   locked threshold.
6. `paired_comparisons.json`: check the ΔF1 and ΔMAE CIs for each strategy vs `source_only`.
7. `metrics/*.json`: `score_threshold` is the new locked threshold; check recall is no
   longer near zero, and the bias is still negative (under-count).
8. `predictor_report.json`: `n_splits`, `n_groups` and out-of-fold Spearman. Weak ranking
   quality is still expected (pilot was 0.12 and 0.19).
9. `ranking_overlap.json`: the five strategies used the same pool and the same budget
   (tiny spread in `used_mm2`).
10. `baseline_gate_v2` exists and its `source_only` metrics use the new threshold. Only then
    compare branches.
11. Cell 23 archived the run to `MyDrive/midogcx_results/`.
12. Update `PROJECT_STATUS.md` with the new numbers and copy the run to the local repo.

---

## 9. Second seed run (pilot_seed2)

Purpose: one independent replicate of the `pilot_v2` experiment, to report seed
variability separately from specimen variability. It trains a second source detector with
seed 7 (tag `source_seed2`) and runs the same acquisition experiment on it (tag
`pilot_seed2`). `pilot_v2` is not changed.

### Settings

- Runtime: **T4 GPU**.
- Cell 14: leave `RETRAIN_BASELINE = False`; it only sets `BASELINE_UPDATES = 500`.
- Cell 21: `RUN_SECOND_SEED = True` (already set in the notebook), `SEED2 = 7`,
  `ALLOW_CPU_SEED2 = False`. Do not change anything else.
- Do not run cells 15, 17 or 18 in this session. Cell 15 would select the new
  `source_seed2` checkpoint, and cells 17 and 18 belong to `pilot_v2`.

### Cells to run (in this order)

| Cell | First line of the cell | What it does |
|---|---|---|
| 2 | `import shutil, subprocess, sys` | Shows the GPU. |
| 3 | `# Colab already ships torch/torchvision (CUDA build) plus numpy, pandas, scipy,` | Sets `DEVICE`, `BATCH_SIZE`. |
| 5 | `import glob, hashlib, os, shutil, subprocess, sys` | Mounts Drive, stages images, checks the code copy. |
| 14 | `import glob, os` | Sets `BASELINE_UPDATES` (reuses the existing baseline). |
| 21 | `# Independent replicate (report seed variability separately from specimen variability).` | Trains `source_seed2`, then runs `pilot_seed2`. |
| 19 | `import glob, json, os` | Prints the table of the newest finished run. |
| 23 | `import glob, os, shutil` | Archives the newest finished run to Drive `midogcx_results/`. |

Cells 6 (`pytest -q`) and 12 (`prepare_regions.py --check`) are optional checks before
the run.

### What happens

- Cell 21 reuses a finished `source_seed2` checkpoint if one exists. Otherwise it trains
  it (500 updates, about 7 min on a T4) with the same out-of-memory retry at batch 2.
- If a `pilot_seed2` run directory already exists, cell 21 passes `--resume`, so a stopped
  run continues from its last finished step. With no such directory it starts a new run.
- Expected cost: about 7 h on a T4, the same as `pilot_v2` (about 23–24 min per branch).
- The run locks its own threshold on `source_calib` from its own calibration predictions.

### What to check when it finishes

Same 12 checks as §8, with `pilot_seed2` in place of `pilot_v2` and seed 7 in
`config.json`. Compare the seed-2 table with the seed-1 table in `PROJECT_STATUS.md`:
report the difference between seeds separately from the specimen confidence intervals.

---

## 10. Longer source baseline (pilot_v2 showed a weak source detector)

On the `pilot_v2` run, `source_only` found 17 of 162 melanoma mitoses (recall 0.105,
F1 0.167). On `source_calib` the best threshold (0.51) gave F1 0.316 with recall 0.25.
The 500-update source detector is weak even on its own domain. A longer baseline is
tried before running more seeds. The original `source_baseline` run is kept.

### Settings in cell 26

- `RUN_LONG_BASELINE = True`
- `LONG_TAG = "source_baseline_long"`
- `LONG_UPDATES = 4000`
- `LONG_CHECKPOINT_EVERY = 250`
- `LONG_EVAL_UPDATES = (1000, 2000, 3000, 4000)` (checkpoints scored for the length choice)
- `LONG_BATCH_SIZE = 2` (same as the 500-update baseline, so only the length changes)
- `ALLOW_CPU_LONG = False`

### Cells to run (in this order, T4 GPU runtime)

| Cell | First line of the cell | What it does |
|---|---|---|
| 2 | `import shutil, subprocess, sys` | Shows the GPU. |
| 3 | `# Colab already ships torch/torchvision (CUDA build) plus numpy, pandas, scipy,` | Sets `DEVICE`. |
| 5 | `import glob, hashlib, os, shutil, subprocess, sys` | Mounts Drive, stages images, checks the code copy. |
| 26 | `# Longer source baseline: more updates, a survival checkpoint every 250 updates.` | Trains `source_baseline_long`, then selects the length. |

Cells 6 (`pytest -q`) and 12 (`prepare_regions.py --check`) are optional checks. Do not
run cells 15, 17, 18 or 21 in this session.

### Upload first

The new script `scripts/select_source_checkpoint.py` and the new cell 26 are part of this
change, and the notebook manifest in cell 5 was regenerated for the new script. Copy
`scripts/select_source_checkpoint.py` into the Drive copy of the project and upload
`notebooks/colab_pipeline.ipynb`, or cell 5 stops with a manifest message.

### How the training length is chosen

`scripts/select_source_checkpoint.py --eval-updates 1000 2000 3000 4000` scores only
the checkpoints at those updates (default 1000, 2000, 3000, 4000; change them with
`--eval-updates` or `LONG_EVAL_UPDATES`). The survival checkpoints at every other 250
updates stay on disk but are not scored. For each scored checkpoint the script works on
the source-domain slides only:

1. locks the threshold on the 5 `source_calib` specimens (pooled F1 sweep 0.05-0.99),
2. scores the 8 `source_assess` specimens at that locked threshold.

Among the checkpoints within 0.01 pooled F1 on `source_assess` of the best one, the
checkpoint with the fewest updates wins. `target_assess` is never read, so the length
is not chosen on the data the acquisition experiment is scored on. Results are written
to `selection/selection.json` and `selection/selection.csv` in the run directory.
After each checkpoint the script prints the time it took and an estimate for each
remaining checkpoint.

### Cost and output

- 4000 updates at the measured 0.76 s/update: about 50 min on a T4.
- Checkpoints: 16 files of about 145 MB, about 2.3 GB on the results disk, plus one
  rolling `resume_state.pth` (optimizer moments, schedule position, epoch position and
  RNG states, about 0.3 GB) while training runs. Cell 26 prints the free space first.
  Lower `LONG_UPDATES` (for example 3000) if space is tight.
- Resume: if the session stops, rerun cell 26. The cell finds `resume_state.pth` and
  passes `--resume`; `train_detector.py` continues the same run directory from the last
  survival checkpoint with the model weights, optimizer moments, update count (the
  learning-rate schedule is a function of it), the epoch index list and position, and
  the RNG states. The same `--set` values are required (config fingerprint check). A
  finished run deletes `resume_state.pth` and writes `train_summary.json`.
- The cell prints `selected update N: <path>`. That path is the checkpoint for the next
experiment. Do not use cell 15's pick: it takes the newest `checkpoint.pth`, which is
the final checkpoint and not necessarily the selected one.
- Raw predictions for the 13 source slides are cached under `selection/`, so re-running
  the selection script skips finished checkpoints.

### Run result (21 December 2026)

Run `20261221-080353_source_baseline_long_s20261026` on a T4 GPU: 4000 updates in
2000.7 s (0.50 s/update), seed 20261026, config fingerprint `f6090531…`. Cells 2, 3, 5 and
26 passed. The run is on Drive at
`MyDrive/midogcx_project/outputs/runs/20261221-080353_source_baseline_long_s20261026`.

| Checkpoint | Threshold | source_calib F1 | source_assess F1 | source_assess TP / FP / FN | source_assess MAE |
|---|---:|---:|---:|---|---:|
| 1000 | 0.77 | 0.256 | 0.062 | 2 / 5 / 55 | 6.25 |
| 2000 | 0.23 | 0.222 | 0.062 | 2 / 5 / 55 | 6.50 |
| **3000 (selected)** | **0.06** | **0.216** | **0.118** | **4 / 7 / 53** | **6.00** |
| 4000 | 0.09 | 0.121 | 0.063 | 2 / 4 / 55 | 6.375 |

Selected update 3000: it is the only checkpoint within 0.01 F1 of the best `source_assess`
F1 (0.118). The longer baseline did not improve on the 500-update baseline (`source_calib`
F1 0.316, `source_assess` F1 0.176).

The Drive run folder lists four leftover `resume_state.pth` files (about 1.16 GB in total)
from intermediate saves. They are not needed; delete them if space is needed.

## 11. Positive-crop source baseline

This run departs from grid-region training for the source detector only. It adds 178
positive-centred 512x512 `source_train` crops with +/-128 px sampling-time jitter to the
745 grid regions (923 training items). The frozen grid, evaluation, calibration and
candidate pool stay unchanged. No target data is used.

### Settings in cell 27

- `RUN_POSITIVE_CROP_BASELINE = True`
- `CROP_TAG = "source_cov"`
- `CROP_UPDATES = 1500`
- `CROP_CHECKPOINT_EVERY = 250`
- `CROP_EVAL_UPDATES = (250, 500, 750, 1000, 1250, 1500)` (all checkpoints scored)
- `CROP_BATCH_SIZE = 2`
- `CROP_JITTER_PX = 128`
- `ALLOW_CPU_CROP = False`

### Cells to run (in this order, T4 GPU runtime)

| Cell | First line of the cell | What it does |
|---|---|---|
| 2 | `import shutil, subprocess, sys` | Shows the GPU. |
| 3 | `# Colab already ships torch/torchvision (CUDA build) plus numpy, pandas, scipy,` | Sets `DEVICE`. |
| 5 | `import glob, hashlib, os, shutil, subprocess, sys` | Mounts Drive, stages images, checks the code copy. |
| 27 | `# Positive-crop source baseline: 1500 updates with jittered crops, then select on source slides.` | Runs the crop data check, trains `source_cov`, then selects the length. |

Cells 6 (`pytest -q`) and 12 (`prepare_regions.py --check`) are optional checks. Do not
run cells 15, 17, 18 or 21 in this session.

### Upload first

The changed files are part of this change, and the notebook manifest in cell 5 is
regenerated. Copy the changed files (including `scripts/check_positive_crops.py`,
`scripts/select_source_checkpoint.py` and `scripts/train_detector.py`) into the Drive copy
and upload `notebooks/colab_pipeline.ipynb`, or cell 5 stops with a manifest message.

### Success criteria fixed before the run

The selected checkpoint must meet all three numbers:

- `source_assess` F1 >= 0.226 (previous best 0.176 + 0.05),
- `source_calib` F1 >= 0.366 (previous best 0.316 + 0.05),
- at least 1000 raw detections on `source_assess` at score floor 0.01 (the collapsed run
  produced 55).

The selection output also reports AP on `source_assess` and pooled
`source_calib`+`source_assess`, plus locked-threshold pooled F1. `target_assess` is never
read. The script writes `selected_criteria` into `selection/selection.json`.

## 12. Acquisition experiment with the frozen source_cov baseline

The selected `checkpoint_u1000.pth` from the finished `source_cov` run is the frozen
source baseline. It meets all three source-role success criteria: `source_assess` F1
0.563, `source_calib` F1 0.468, and 8,880 raw detections on `source_assess`. Do not use
`outputs/runs/20261221-143224_source_cov_s20261026/checkpoint.pth`; that is the final
u1500 checkpoint, not the selected one.

### Settings in cells 15, 17 and 18

- Cell 15: `FROZEN_SOURCE_CKPT = "outputs/runs/20261221-143224_source_cov_s20261026/checkpoint_u1000.pth"`.
  The cell stops if that file is missing; it does not fall back to the newest checkpoint.
- Cell 17: `GATE_TAG = "baseline_gate_v3"`. It runs `--stop-after-control`.
- Cell 18: `PILOT_TAG = "pilot_v3"`, `ALLOW_CPU_PILOT = False`. It passes
  `--resume` only when a run with this tag already exists; otherwise it starts a new run.
- Config overrides: none. `configs/base.yaml` gives five strategies, a 20% tissue-area
  budget, 500 adaptation updates per branch, batch size 2, seed 20261026, threshold search
  0.05-0.99 in steps of 0.01, and predictor roles `source_calib` + `source_assess`.
  `target_assess` is used only for final scores.

### Cells to run (in this order, T4 GPU runtime)

| Cell | First line of the cell | What it does |
|---|---|---|
| 2 | `import shutil, subprocess, sys` | Shows the GPU. |
| 3 | `# Colab already ships torch/torchvision (CUDA build) plus numpy, pandas, scipy,` | Sets `DEVICE`. |
| 5 | `import glob, hashlib, os, shutil, subprocess, sys` | Mounts Drive, stages images, checks the code copy. |
| 15 | `import os, torch` | Loads the frozen `checkpoint_u1000.pth`. |
| 17 | `# GATE: evaluate the unadapted control before spending time on any branch.` | Runs the gate `baseline_gate_v3`. |
| 18 | `# Five matched adaptation branches plus the source_only control, all on one device.` | Starts or resumes `pilot_v3`. |
| 19 | `import glob, json, os` | Prints `comparison.csv` and the predictor report. |
| 23 | `import glob, os, shutil` | Copies results to Drive `midogcx_results/`. |

Cells 6 (`pytest -q`) and 12 (`prepare_regions.py --check`) are optional checks. Do not
run cell 21 in this session; it is for the separate second-seed run.

### Review the gate first

After cell 17, read the `source_only` table. Only run cell 18 if precision, recall and F1
are usable. A near-zero control cannot support the comparison.

### Resume

If the session stops, rerun cell 18. It finds the newest `*_pilot_v3` run and
passes `--resume`, so finished steps are reused. The checkpoint path and config must match
the saved run. To start a fresh run, delete the old `*_pilot_v3` directory first.

### Upload first

This change edits only the notebook (and this runbook). The notebook is excluded from the
cell 5 manifest, so no manifest update is needed. Upload `notebooks/colab_pipeline.ipynb`
to the Drive copy. The frozen checkpoint must already be on Drive at
`outputs/runs/20261221-143224_source_cov_s20261026/checkpoint_u1000.pth`; it is present in
the finished `source_cov` run folder.
