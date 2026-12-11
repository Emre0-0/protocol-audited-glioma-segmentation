"""Analyze all six completed tables, pairing by case and seed."""
import os
from pathlib import Path
import csv
import json

import numpy as np
from scipy.optimize import brentq
from scipy.stats import nct, t

from evaluate import (ARMS, HERE, REF, REGIONS, SEEDS, TRAIN, checkpoint, cohort,
                      output, read, require)


def load(groups):
    ids = groups["all183"]
    refs = read(REF / "validation_reference_hashes.json")
    pairs, hashes, starts = [], set(), []
    for seed in SEEDS:
        arms, initial = [], []
        for arm in ARMS:
            _, digest = checkpoint(seed, arm)
            require(digest not in hashes, "Duplicate checkpoint")
            hashes.add(digest)
            init = read(TRAIN / f"seed_{seed}" / arm / "initialization.json")
            require(init["seed"] == seed and init["arm"] == arm and sorted(init["evaluation"]) == ids, "Wrong initialization")
            initial.append(init["initial_network_sha256"])
            with (output(seed, arm) / "official.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            by_id = {r["case_id"]: r for r in rows}
            require(len(rows) == len(ids) and set(by_id) == set(ids), "Incomplete or duplicated cases")
            require(all(int(r["seed"]) == seed and r["arm"] == arm and r["checkpoint_sha256"] == digest
                        and r["reference_sha256"] == refs[r["case_id"]] for r in rows), "Score provenance mismatch")
            a = np.array([[float(by_id[c][r + "_LesionWise_Score_Dice"]) for r in REGIONS] for c in ids])
            require(np.all((a >= 0) & (a <= 1)), "Invalid Dice")
            arms.append(a.mean(axis=1))
        require(initial[0] == initial[1] and initial[0] not in starts, "Unpaired or repeated initialization")
        starts.append(initial[0])
        pairs.append(arms)
    return np.array(pairs)


def clustered(delta, cases, rng, draws):
    # Common subject multiplicities across seeds and both arms; retain all visits.
    _, ix = np.unique([c.rsplit("-", 1)[0] for c in cases], return_inverse=True)
    counts = np.bincount(ix)
    totals = np.zeros((len(counts), delta.shape[0]))
    np.add.at(totals, ix, delta.T)
    weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=draws)
    return (weights @ totals) / (weights @ counts)[:, None]


def summarize(data, groups, draws=10000, random_seed=20261205):
    ids = groups["all183"]
    require(data.shape == (3, 2, len(ids)), "Expected seed x arm x scan")
    rng = np.random.default_rng(random_seed)
    delta = data[:, 1] - data[:, 0]
    points, boots, means = {}, {}, {}
    for g, cs in groups.items():
        idx = [ids.index(c) for c in cs]
        means[g] = data[:, :, idx].mean(axis=2)
        points[g] = delta[:, idx].mean(axis=1)
        boots[g] = clustered(delta[:, idx], cs, rng, draws)
    g = "difference_of_changes"
    points[g] = points["exposed"] - points["unexposed"]
    boots[g] = boots["exposed"] - boots["unexposed"]
    means[g] = means["exposed"] - means["unexposed"]
    crit = t.ppf(.975, 2)
    multiplier = brentq(lambda x: nct.sf(crit, 2, x) + nct.cdf(-crit, 2, x) - .80, 0, 30)
    result = {}
    for g, v in points.items():
        patient = boots[g].mean(axis=1)
        vp = float(patient.var(ddof=1))
        vs = 0.0 if np.ptp(v) == 0 else float(v.var(ddof=1))
        est = float(v.mean())
        joint_se = float(np.sqrt(vp + vs / 3))
        result[g] = dict(by_seed={s: dict(clean=float(m[0]), exposed=float(m[1]), delta=float(d))
                                  for s, m, d in zip(SEEDS, means[g], v)},
                         delta=est, patient_ci95=np.quantile(patient, [.025, .975]).tolist(),
                         patient_bootstrap_se=vp**.5, between_seed_variance=vs, between_seed_sd=vs**.5,
                         seed_only_scope="conditional on fixed patients",
                         seed_only_mde80=multiplier * np.sqrt(vs / len(SEEDS)) if vs > 0 else None,
                         seed_only_ci95=[est - crit * (vs/3)**.5, est + crit * (vs/3)**.5],
                         approximate_combined_se=joint_se,
                         approximate_combined_ci95=[est-crit*joint_se, est+crit*joint_se],
                         approximate_combined_mde80=multiplier*joint_se if joint_se > 0 else None)
    return result


if __name__ == "__main__":
    groups = cohort()
    results = summarize(load(groups), groups)
    dest = Path(os.environ["MRI_AUDIT_OUTPUT"]) / "m1_analysis.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(seeds=SEEDS, bootstrap_seed=20261205, draws=10000,
                                  contrasts=results), indent=2, allow_nan=False))
    tmp.replace(dest)
