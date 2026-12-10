# Data and provenance

Request the BraTS 2024 post-treatment glioma cohort through the [BraTS 2024 Adult Glioma Post-Treatment Challenge on Synapse](https://www.synapse.org/Synapse:syn53708249/wiki/627500).
ADNI and OASIS are relevant only to the retained exploratory pretraining code.
No MRI, mask, DICOM, per-case clinical measurement, or weight file is included here.

The source used in the study was a supplied **processed NPZ archive**, not a
fresh conversion of a new public download. Each file contains `image` shaped
`(4, X, Y, Z)`, `seg` shaped `(X, Y, Z)`, and scalar `case_id`. Channel order is
T1n, T1c, T2w, T2f. Labels are 0 background, 1 NETC, 2 SNFH, 3 ET, 4 RC.
WT is labels 1+2+3; TC is labels 1+3. RC is not included in WT or TC.

The audited conversion preserves the archive arrays and uses an identity
affine with 1-mm spacing. It cannot recover scanner orientation or spatial
metadata discarded upstream. Do not use that conversion for arbitrary
unprocessed MRI or claim it reconstructs the raw acquisition pipeline.
Original archive availability and preprocessing provenance remain dependencies
for reproducing the historical experiment.

The [split table](../processed/brats_subject_grouped_protocol_v1/brats2024_gli_split_assignments.csv) is archived in [Zenodo r3](https://doi.org/10.5281/zenodo.25062051). The pseudonymous scan and subject IDs originate from the BraTS 2024 challenge organizers and contributing institutions (Synapse project `syn53708249`); the study authors added the fold and cohort assignments. This table is distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), separate from the software license.

The columns are `scan_id`, `subject_id`, `fold` and `cohort`. For development scans, `fold` gives the single fold in which the scan was held out for evaluation. For the 195 separate holdout scans, `fold` is empty by design. Run `python scripts/verify_release.py` on the current main branch to check every assignment against the released cohort lists and nnU-Net splits.

All time points with the same `BraTS-GLI-xxxxx` subject prefix belong together.
Per-case label-presence flags and volumes have been removed from the public
assignment CSVs. For analysis of size subgroups, compute those measurements
from authorized reference masks using the provided evaluation/analysis code.

`scripts/create_brats_subject_grouped_protocol.py` records the original split
construction, including candidate balancing by label presence and volume.
Its source feature table is not included. Use the preserved split files to
reproduce this study rather than selecting a new favorable partition.

Public aggregate tables can be inspected immediately. To regenerate their
confidence intervals, supply the original case-level official metric CSVs
privately in the documented directory structure. Missing case-level inputs
cannot be replaced by aggregate means to reconstruct a valid bootstrap CI.

The study's 195-scan holdout was opened once and has already informed the
reported retrospective analysis. It is not available for further tuning or
for relabeling as a new independent test cohort.
