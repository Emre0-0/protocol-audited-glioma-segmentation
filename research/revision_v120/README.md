# Matched exposure and training-duration controls

All results are retrospective. The two new experiments use fold 0 of the development set. The separate 195-scan cohort was not used in either one. Source identifiers, predictions, raw MRI, subject-linked scores, model weights, correspondence and private lock files are not part of this addition.

## Reproduce the tables

From the repository root, on Python 3.10 or 3.11:

```sh
python scripts/verify_release.py
python scripts/verify_revision.py
python scripts/verify_round2.py
```

These public checks use the standard library. They verify byte hashes, derive the paired point estimates from the arm means and detection counts, and reconcile fold counts with the pooled volume bins. They do **not** regenerate patient bootstrap intervals from aggregate data. To redraw the descriptive lesion-detection curves, install the analysis dependencies and run `python research/revision_v120/tables/plot_released_counts.py`. The PDF is written next to the input CSV.

With authorized copies of the experiment records, run:

```sh
python -m pip install -r requirements-analysis.txt
python scripts/verify_round2.py --work "/path/to/study-workspace"
```

This reads, without modifying, the six M1 official CSVs, the archived splits, hashes, initialization records and final checkpoints, the M4 official score records, fold-0 specialist/baseline/fusion tables and the matched control summary. It writes both bootstrap analyses to a temporary directory and checks **every** contrast and interval against the deposited JSON (absolute/relative tolerance 1e-12). No new training or evaluation of the secondary cohort is performed.

## Experiment and table index

| Question | Evidence and code (relative to this directory unless noted) |
|---|---|
| Does training on another visit from the same patient change Dice? | `protocol/m1.txt`, `protocol/m1_training.json`, `training/train_pair.py`, `scoring/evaluate.py`, `scoring/analyze.py`, `tables/m1_analysis.json`. Three paired seeds; 40 exposed index patients, 39 unexposed longitudinal controls; 183 common evaluation scans in all. Positive differences mean exposed minus clean. Patient intervals condition on fitted models; paired-seed intervals condition on this cohort. The design sensitivity is a plug-in estimate, not a test of equivalence. |
| What does another 120 epochs of standard training explain? | `training/m4/model.py`, `training/m4/run.py`, `training/m4/score.py`, `scoring/paired_m4.py`, `protocol/m4_recipe.json`, `tables/m4_fold0_summary.json`, `tables/m4_paired_et_contrasts.json`. Starting epoch 245, optimizer and schedule restarted, fixed final epoch of continuation; scan-level ET Dice, lesion TP/FN/FP, sensitivity, precision, F1 and paired intervals. 223 scans, not the 183-scan M1 cohort. |
| Who was exchanged, and does historical overlap explain the legacy gap? | Original assignments, donor matching, cohort and single-run score extracts remain under `../reviewer_revision/`. The matched three-seed analysis is additional, not pooled with the original experiment. For the observational sibling-count/visit regression, see `historical/round2_review/extra_checks.py` and `tables/historical_dose.csv`. |
| How did lesion size and filtering affect detection? | `historical/round2_lesions/analyze.py`; `tables/recall_bins.csv`, `fold_coverage.csv`, `regional_dice.csv`, `oof_individual_et.csv` and `plot_released_counts.py` in `tables/`. Volumes are those of scorer-grouped reference lesions in template space. Per-scan label burden is not individual lesion size. |
| How did the standalone specialist and fusion change ET errors? | `historical/round2_fusion/` includes the separate ET scorer and its comparison with the vendored evaluator. Aggregate results: `tables/detection.csv`, `strata.csv`, `denominator_check.csv`, `holdout_changes.csv` and `negative_transitions.csv`. Native voxel ET Dice in `tables/specialist_native.json` is a different endpoint. |
| Are scores sensitive to eligibility, empty regions or penalized HD95? | `historical/audit_reference_eligibility.py`, `raw_empty_audit.py` and `audit_hd95.py` under `historical/`; `tables/reference_eligibility.csv`, `raw_empty_counts.csv`, `hd95_decomposition.csv`. Matched-lesion HD95 is conditional on a match. |
| Do checkpoint timing, architecture or sparse changes affect interpretation? | `tables/fixed_checkpoints.csv`, `within_pipeline.csv`, `secondary_changed.csv`; builders in `historical/round2_review/`. Native ET verification is separate from official lesion-wise scoring. Benchmark context, external generalization and ethics are not new training experiments. |

## Authorized training and inference

The new scripts retain the study's fold-0 split, recipe checks and vendored scorer. They are not a one-command reconstruction from a fresh BraTS download. Work in a **separate writable copy** of the study workspace, not the preserved audit. Do not run alongside a historical queue. Use trusted original checkpoint files only.

Set `MRI_AUDIT_WORK` to that workspace; `MRI_PROJECT` to the authorized, extracted release tree containing `experiments/` and `processed/`; and `MRI_AUDIT_OUTPUT` to an existing empty output directory. On PowerShell, set these as `$env:MRI_AUDIT_WORK`, `$env:MRI_PROJECT` and `$env:MRI_AUDIT_OUTPUT`. Required inputs include the original matched-design and cohort manifests, `specialist_crossfit/preprocessed/`, reference hashes and trainer source, and `fixed_epoch_pilot/model/` with its original checkpoints. The selected image data and weights are not redistributed. Historical secondary analyses additionally use `MRI_ARCHIVE_DIR` (authorized ZIPs) and `MRI_RECORDED_PROJECT_ROOT` (the path prefix recorded in archived prediction metadata). Private-input builders can write identifiable intermediate records: never upload their working directories.

From this directory in the matching CUDA/nnU-Net training environment (recorded versions in `protocol/m4_recipe.json`):

```sh
python training/train_pair.py 20261205 clean
python training/train_pair.py 20261205 exposed
python scoring/evaluate.py infer --seed 20261205 --arm clean --project "/path/to/extracted-study"
python scoring/evaluate.py score --seed 20261205 --arm clean
```

Train clean then exposed for each of 20261205, 20261206 and 20261207; infer and score **both arms at each seed**. Use the GPU environment for inference and the analysis environment with the vendored BraTS dependencies for scoring. The clean arm of the last archived pair resumed after epoch 20 from its last completed checkpoint; augmentation streams are not guaranteed bitwise identical across restarts. New training runs need not reproduce checkpoint bytes. The provenance hashes identify the archived runs.

```sh
python training/m4/run.py check
python training/m4/run.py start
python training/m4/run.py validate
python training/m4/score.py
```

For a new fit use an empty run directory; do not remove archived evidence to make a command run. The M4 start is the original baseline best checkpoint, not a retrained look-alike. The historical input layout and local resources required for inference, cases, reference volumes and checkpoints are distinct from the public aggregate checks above.
