# Protocol-audited post-treatment glioma segmentation

Code accompanying **Protocol-Audited Subject-Disjoint Evaluation Reveals Small-Lesion Failure Modes in Post-Treatment Glioma Segmentation** by Emre Karabaca and Evin Sahin Sadik.

[![Release checks](https://github.com/Emre0-0/protocol-audited-glioma-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/Emre0-0/protocol-audited-glioma-segmentation/actions/workflows/ci.yml)

This repository provides the subject-grouped partition, nnU-Net training configuration, frozen ET-component filtering, official BraTS 2024 evaluation, and subject-cluster statistical analysis. The study concerns evaluation reliability and small-lesion failure modes; it does not introduce a new architecture or establish clinical readiness.

## Archived materials and scan assignments

The [scan assignment CSV](processed/brats_subject_grouped_protocol_v1/brats2024_gli_split_assignments.csv) is the same file distributed in [Zenodo 1.1.0-r3](https://doi.org/10.5281/zenodo.25062051). Each row identifies a BraTS scan, its subject, its held-out fold (0-4 for development scans; blank for the separate holdout), and its cohort. These are this study's partitions, not the official challenge splits.

Use **r3** to cite the assignments and accompanying code subset. Use [Zenodo 1.1.0-r2](https://doi.org/10.5281/zenodo.24870603) for the earlier software and aggregate analyses. The r3 ZIP is not a superset of r2; it does not contain score tables. Both are archives of study materials, not article DOIs. The [v1.1.0 Git tag](https://github.com/Emre0-0/protocol-audited-glioma-segmentation/tree/v1.1.0) remains unchanged.

## Paired training controls (v1.2.0)

Run `python scripts/verify_round2.py` to check the new aggregate training contrasts and lesion counts without MRI data. The [experiment and table index](research/revision_v120/README.md) distinguishes the three paired exposure runs from the earlier single-run experiment and the +120-epoch control from the specialist itself. It also documents how to recompute intervals from authorized records. The historical v1.1.0 results have not been replaced.

| Fold-0 development comparison | Endpoint | Estimate (95% patient-cluster interval) |
|---|---|---|
| M1: exposed minus clean training; three paired seeds, 40 exposed index patients | Six-region lesion-wise Dice difference | +0.0076 (-0.0161 to +0.0292) |
| M4: fusion minus baseline continued for 120 epochs; 223 scans, 103 patients | Lesion-wise ET Dice difference | +0.0207 (-0.0012 to +0.0487) |

Both intervals include zero. Neither experiment evaluated the separate holdout. M1 is distinct from the original single-run comparison; M4 compares equal additional epoch budgets, not a change in loss alone.

## November revision (v1.1.0)

From the repository root, run the following with Python 3.10 or 3.11. Neither command needs scans, model weights, or a GPU.

```bash
python scripts/verify_release.py
python scripts/verify_revision.py
```

The second command reads the paired six-region scores for 1,155 development scans and 40 exposed index scans, and the ET detection counts. It reports the five-fold baseline-to-V2 change (0.7634 to 0.7712), missed eligible ET lesions in the lowest volume decile (68 of 109), and the single-fold longitudinal exposure contrast (0.7760 to 0.7831). The latter is a single training comparison, not an estimate of how much leakage inflated the historical Dice.

The [revision directory](research/reviewer_revision/) includes the frozen cohort, specialist recipe, weight checks, scoring code, and full-precision summary tables. Public scan scores are rounded to six decimals and sorted by score, with no case identifiers or linkage between tables. They reproduce the point estimates at manuscript precision, not the patient-cluster confidence intervals. Those require the original subject mapping and authorized scoring records. The ET counts are pooled, not individual lesion records. The OOF and exposure analyses do not use the retrospective holdout.

## Reported study

The source cohort contains 1,350 scans from 613 subjects. Development comprises 1,155 scans from 521 subjects, evaluated across five subject-disjoint folds. The secondary retrospective holdout contains 195 scans from 92 subjects. All time points from a subject stay together.

| Region | Pooled OOF lesion-wise Dice | Lesion-wise HD95 (mm) |
| --- | ---: | ---: |
| WT | 0.7979 | 36.19 |
| TC | 0.7313 | 50.75 |
| NETC | 0.8130 | 32.13 |
| SNFH | 0.8019 | 33.27 |
| ET | 0.7315 | 50.80 |
| RC | 0.7048 | 50.56 |

The six-region mean Dice is **0.7634 (95% subject-cluster CI 0.7519-0.7746)**. These are pooled out-of-fold predictions, not a five-model ensemble evaluated on its own training subjects. Full-precision estimates, confidence intervals, fold tables, detection metrics, and holdout comparisons are in [the statistics directory](experiments/publication_integrity_v1/statistics).

The retrospective holdout comparison is 0.7592 for the fold-0 baseline and 0.7623 for frozen V2: difference +0.0031, paired 95% CI [-0.0029, +0.0100]. This does not establish superiority. The earlier 945/202/203 case-level split had longitudinal subject overlap and is excluded from confirmatory claims. The holdout was defined after legacy exploration and is not an untouched external test set.

## Quick start: inspect the release without MRI data

Use Python 3.10. The release verifier only needs the standard library:

```bash
git clone --branch v1.2.0 https://github.com/Emre0-0/protocol-audited-glioma-segmentation.git
cd protocol-audited-glioma-segmentation
python scripts/verify_release.py
```

For statistics tests and plotting:

```bash
python -m venv .venv
# Activate .venv using your shell, then:
python -m pip install -r requirements-analysis.txt
python -m unittest discover -s tests -v
python scripts/render_report.py --output-dir outputs/review
```

The report command renders the published aggregate tables and plots without accessing scans. It does not recompute the confidence intervals from individual cases. See [reproduction instructions](docs/REPRODUCING.md) for the separate case-level statistics workflow and training commands.

See [release validation](docs/VALIDATION.md) for the checks performed and what they do not establish.

## Contents

| Location | Purpose |
| --- | --- |
| `research/grouped_fivefold_cv_v11/` | Grouped 250-epoch training and fold validation |
| `research/grouped_general_sota_v1/` | Region-aware specialist, loss, and warm-start runner |
| `research/grouped_et_topology_guard_v2/` | Frozen ET filtering and RC-topology guard |
| `research/final_locked_test_v1/` | Historical model/inference locks and paired holdout analysis |
| `research/publication_integrity_v1/` | Integrity checks, subject-cluster CIs, sign-flip tests, tables |
| `research/vendor/BraTS-2024-Metrics/` | Pinned official evaluation implementation and upstream license |
| `processed/brats_subject_grouped_protocol_v1/` | Fixed splits and pseudonymous identifier-only assignments |
| `processed/nnunet_preprocessed/Dataset503_BraTS2024Grouped4Ch/` | Fixed dataset and 10.5-GB/9-GB plans, no image arrays |
| `src/`, legacy training scripts, `configs/` | Exploratory pretraining/custom U-Net code retained for audit |
| `docs/` | Training recipe, data requirements, manuscript-to-code map, provenance |

The legacy names containing `sota` are historical experiment identifiers, not claims of state-of-the-art performance. The exploratory pretraining code is not part of the primary grouped nnU-Net result.

## Data and model availability

MRI volumes, masks, case-linked metric tables, checkpoint weights and private logs are not distributed here. The unlinked revision extracts contain model scores only. Dataset access must be obtained from the respective providers. [DATA_ACCESS.md](docs/DATA_ACCESS.md) describes the imaging inputs and the limits of reproducing the original processed archive.

Training from authorized input data is supported. Exact reproduction of historical masks additionally requires the authors' original checkpoints; these are maintained separately, and no public download is claimed. Hardware-dependent kernels mean retraining is not guaranteed to be bitwise identical.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite this software version. Project-authored code is provided under the [MIT License](LICENSE). Vendored code retains its own license and attribution; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The split table is licensed separately under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); see [source and attribution](docs/DATA_ACCESS.md). The software license does not grant rights to the MRI data or model weights.
