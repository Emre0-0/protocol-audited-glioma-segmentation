"""Explicit, single-arm M1 inference or CPU official scoring; never train."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ROOT = Path(os.environ["MRI_AUDIT_WORK"]).resolve()
OUT = ROOT / "round2_training/evaluation/outputs"
TRAIN = ROOT / "round2_training/m1"
OLD = ROOT / "fold0_overlap_single_run"
VENDOR = REPO / "research/vendor/BraTS-2024-Metrics"
REF = ROOT / "specialist_crossfit"
GT = REF / "preprocessed/Dataset503_BraTS2024Grouped4Ch/gt_segmentations"
SEEDS = (20261205, 20261206, 20261207)
ARMS = ("clean", "exposed")
REGIONS = "WT TC NETC SNFH ET RC".split()
KEYS = "LesionWise_Score_Dice LesionWise_Score_HD95 Num_TP Num_FN Num_FP".split()
sys.dont_write_bytecode = True


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else streamhash(f)


def streamhash(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(4 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def verified(p, digest):
    require(sha(p) == digest, f"Hash mismatch: {p}")
    return read(p)


def cohort():
    c = verified(OLD / "cohort.json", "a92848d00f95c5a2b6eb6d63358c8449bf513162e6b0219794ba072ccffac288")
    d = verified(ROOT / "matched_overlap_design.json", "e5c521c7702c1dce29b944bea21d539b3c4482cad1743c46a805359d084491bd")
    ids = sorted(c["validation_monitor"])
    groups = dict(exposed=d["exposed_evaluation"], unexposed=d["unexposed_longitudinal_evaluation"], all183=ids)
    pats = lambda cs: {i.rsplit("-", 1)[0] for i in cs}
    e, u = groups["exposed"], groups["unexposed"]
    require(len(ids) == len(set(ids)) == 183 and len(pats(ids)) == 103, "Incorrect evaluation set")
    require(len(e) == len(pats(e)) == 40 and len(u) == len(pats(u)) == 39 and not pats(e) & pats(u), "Incorrect index strata")
    require(set(e + u) <= set(ids) and not set(ids) & set(c["train"] + c["excluded_sibling_scans"]), "Cohort leakage")
    return groups


def checkpoint(seed, arm):
    base = (TRAIN / f"seed_{seed}" / arm).resolve()
    d = read(base / "completed.json")
    cp = (base / d["checkpoint"]).resolve()
    require(cp.is_relative_to(base) and cp.name == "checkpoint_final.pth" and cp.parent.name == "fold_0", "Unexpected checkpoint")
    require(d.get("epoch", 250) == 250 and d.get("arm", arm) == arm and d.get("seed", seed) == seed, "Incorrect completion metadata")
    digest = sha(cp)
    require(d["sha256"] == digest and d["epoch"] == 250, "Checkpoint digest or epoch mismatch")
    return cp, digest


def output(seed, arm):
    return OUT / f"seed_{seed}" / arm


def provenance(seed, arm, digest, case, inputs):
    return dict(seed=seed, arm=arm, checkpoint_sha256=digest, case_id=case, inputs=inputs)


def check_prediction(dest, prov):
    c = prov["case_id"]
    pred = dest / (c + ".nii.gz")
    record = read(dest / (c + ".json"))
    require(record == dict(prov, prediction_sha256=sha(pred)), f"Stale prediction: {c}")
    return record


def input_manifest():
    return verified(OLD / "clean_final_manifest.json", "2f206b648cb372c447ab900a250a0f26d564f5bd71530db86d2e664d4e6d664e")["scans"]


def infer(seed, arm, project, ids, cp, digest, dest, inputs):
    os.environ["nnUNet_compile"] = "false"
    sys.path.insert(0, str(REPO / "research/reviewer_revision"))
    import nibabel as nib
    import torch
    from pilot_checkpoint_inference import PacedPredictor
    from stage_revision_input import index_inputs, stage

    # The custom training class is not registered in nnU-Net's predictor lookup.
    # Reuse the archived inference architecture, replacing ALL weights before prediction.
    meta = torch.load(cp, map_location="cpu", weights_only=False)
    require(meta["current_epoch"] == 250 and meta["init_args"]["fold"] == 0, "Not final fold-0 epoch 250")
    predictor = PacedPredictor(allow_tqdm=False)
    model = ROOT / "fixed_epoch_pilot/model"
    predictor.initialize_from_trained_model_folder(str(model), (0,), "checkpoint_final.pth")
    require(tuple(meta["inference_allowed_mirroring_axes"]) == tuple(predictor.allowed_mirroring_axes) == (0, 1, 2), "Mirroring mismatch")
    state = meta.pop("network_weights")
    original = predictor.list_of_parameters[0]
    require(state.keys() == original.keys() and all(state[k].shape == original[k].shape for k in state), "Architecture mismatch")
    predictor.list_of_parameters = [state]
    del meta, original
    prefix = "processed/nnunet_raw/Dataset503_BraTS2024Grouped4Ch/imagesTr/"
    local = {}  # Explicit --project only; never scan the user downloads directory.
    for c in ids:
        prov = provenance(seed, arm, digest, c, inputs[c]["input_hashes"])
        marker = dest / (c + ".json")
        if marker.exists():
            check_prediction(dest, prov)
            continue
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            t = Path(temp)
            files = []
            for j, h in enumerate(prov["inputs"]):
                f = t / f"{c}_{j:04d}.nii.gz"
                stage(project, prefix + f.name, f, local)
                require(sha(f) == h, f"Input mismatch: {f.name}")
                files.append(str(f))
            predictor.predict_from_files_sequential([files], [str(t / c)])
            pred = t / (c + ".nii.gz")
            img, ref = nib.load(pred), nib.load(GT / pred.name)
            require(img.shape == ref.shape and np.allclose(img.affine, ref.affine, atol=1e-5, rtol=0), "Geometry mismatch")
            require(set(np.unique(np.asarray(img.dataobj))) <= set(range(5)), "Invalid labels")
            rec = dict(prov, prediction_sha256=sha(pred))
            pred.replace(dest / pred.name)
            tmp = t / "marker.json"
            tmp.write_text(json.dumps(rec))
            tmp.replace(marker)


def official(pred, gt, scratch):
    require(sha(VENDOR / "metrics_GLI.py") == "3826004ac62cd13ee9c910c8be683702c9716051da1595acccbd96595f970cc2", "Unexpected scorer")
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    np.Inf = np.inf
    from metrics_GLI import get_LesionWiseResults
    cwd = Path.cwd()
    pred, gt = pred.resolve(), gt.resolve()
    with tempfile.TemporaryDirectory(dir=scratch) as t:
        try:
            os.chdir(t)
            df, _ = get_LesionWiseResults(pred.as_posix(), gt.as_posix(), "BraTS-GLI")
        finally:
            os.chdir(cwd)
    df = df.set_index("Labels")[KEYS]
    require(len(df) == 6 and set(df.index) == set(REGIONS) and np.isfinite(df.to_numpy()).all(), "Invalid metrics")
    return {r + "_" + k: df.loc[r, k] for r in REGIONS for k in KEYS}


def score(seed, arm, ids, digest, dest, inputs):
    refs = read(REF / "validation_reference_hashes.json")
    cache = dest / "scores"
    cache.mkdir(exist_ok=True)
    scorer = sha(VENDOR / "metrics_GLI.py")
    require(scorer == "3826004ac62cd13ee9c910c8be683702c9716051da1595acccbd96595f970cc2", "Unexpected scorer")
    rows = []
    for c in ids:
        rec = check_prediction(dest, provenance(seed, arm, digest, c, inputs[c]["input_hashes"]))
        pred = dest / (c + ".nii.gz")
        gt = GT / pred.name
        require(sha(gt) == refs[c], f"Invalid reference: {c}")
        tag = dict(seed=seed, arm=arm, checkpoint_sha256=digest, case_id=c,
                   prediction_sha256=rec["prediction_sha256"], reference_sha256=refs[c], scorer_sha256=scorer)
        record = cache / (c + ".json")
        if record.exists():
            saved = read(record)
            require(saved["tag"] == tag, f"Stale score: {c}")
            metrics = saved["metrics"]
        else:
            metrics = {k: float(v) for k, v in official(pred, gt, dest).items()}
            tmp = record.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(tag=tag, metrics=metrics), allow_nan=False))
            tmp.replace(record)
        require(set(metrics) == {r+"_"+k for r in REGIONS for k in KEYS} and
                np.isfinite(list(metrics.values())).all(), f"Invalid cached score: {c}")
        rows.append(dict(tag, **metrics))
    tmp = dest / "official.csv.tmp"
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest / "official.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("infer", "score"))
    p.add_argument("--seed", required=True, type=int, choices=SEEDS)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--project", type=Path, help="Raw release root; required for infer")
    a = p.parse_args()
    if a.mode == "infer" and not a.project:
        p.error("infer requires --project")
    ids = cohort()["all183"]
    inputs = input_manifest()
    require(set(inputs) == set(ids), "Input manifest cohort mismatch")
    cp, digest = checkpoint(a.seed, a.arm)
    dest = output(a.seed, a.arm)
    dest.mkdir(parents=True, exist_ok=True)
    if a.mode == "infer":
        infer(a.seed, a.arm, a.project, ids, cp, digest, dest, inputs)
    else:
        score(a.seed, a.arm, ids, digest, dest, inputs)
