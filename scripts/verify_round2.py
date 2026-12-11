"""Recalculate public aggregate contrasts; optionally replay both private-input analyses."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1] / "research/revision_v120"
TABLE = BASE / "tables"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(p):
    return json.loads(p.read_bytes())


def close(x, y):
    check(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12), f"Mismatch: {x} vs {y}")


def rows(name):
    with (TABLE/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="Optional authorized experiment workspace; never downloads private data")
    args = parser.parse_args()
    m1 = read(TABLE/"m1_analysis.json")
    models = read(BASE/"protocol/m1_training.json")["models"]
    check(len(models)==6 and len({m["final_sha256"] for m in models})==6, "Six distinct final models required")
    check(all(m["epoch"]==250 for m in models), "Expected fixed final epoch")
    check(len({m["initial_sha256"] for m in models})==3, "Repeated or unpaired starts")
    for s in m1["seeds"]:
        pair=[m for m in models if m["seed"]==s]
        check(len(pair)==2 and {m["arm"] for m in pair}=={"exposed","clean"} and
              pair[0]["initial_sha256"]==pair[1]["initial_sha256"], "Invalid training pair")
    for q in m1["contrasts"].values():
        ds = [p["exposed"]-p["clean"] for p in q["by_seed"].values()]
        close(mean(ds), q["delta"])
        close(stdev(ds), q["between_seed_sd"])
    primary=m1["contrasts"]["exposed"]
    check(round(primary["delta"],4)==.0076 and [round(x,4) for x in primary["patient_ci95"]]==[-.0161,.0292], "M1 reference mismatch")
    m4=read(TABLE/"m4_paired_et_contrasts.json")
    check((m4["scans"],m4["subjects"],m4["bootstrap_draws"])==(223,103,10000), "M4 cohort mismatch")
    for r in m4["results"]:
        close(m4["arms"][r["arm"]][r["metric"]]-m4["arms"][r["comparator"]][r["metric"]],r["estimate"])
    for a,c in m4["counts"].items():
        tp,fp,fn=c["TP"],c["FP"],c["FN"]
        close(tp/(tp+fn),m4["arms"][a]["sensitivity"])
        close(tp/(tp+fp),m4["arms"][a]["precision"])
    delta=m4["arms"]["fusion"]["ET_Dice"]-m4["arms"]["baseline_plus120"]["ET_Dice"]
    check(round(delta,4)==.0207, "M4 fusion comparison mismatch")
    bins=rows("recall_bins.csv")
    for row in (r for r in bins if r["fold"]=="pooled"):
        folds=[r for r in bins if r["fold"]!="pooled" and (r["region"],r["upper_inclusive"])==(row["region"],row["upper_inclusive"])]
        check(len(folds)==5 and all(sum(int(r[k]) for r in folds)==int(row[k]) for k in ("eligible","detected","missed")), "Pooled lesion counts differ")
    print(f"M1: mean paired Dice difference {primary['delta']:+.4f} (40 exposed index patients)")
    print(f"M4: fusion minus +120 baseline ET Dice {delta:+.4f} (223 scans); RC/ET bin totals verified")
    if args.work:
        with tempfile.TemporaryDirectory() as tmp:
            env=dict(os.environ, MRI_AUDIT_WORK=str(args.work.resolve()), MRI_AUDIT_OUTPUT=tmp)
            for script,name in [("analyze.py","m1_analysis.json"),("paired_m4.py","m4_paired_et_contrasts.json")]:
                subprocess.run([sys.executable,"-B",str(BASE/"scoring"/script)],env=env,check=True)
                compare(read(Path(tmp)/name),read(TABLE/name))
        print("Paired analyses reproduced from authorized records, including intervals (numeric tolerance 1e-12).")


def compare(a,b):
    if isinstance(b,dict):
        check(a.keys()==b.keys(),"Unexpected keys")
        for k in b:
            compare(a[k],b[k])
    elif isinstance(b,list):
        check(len(a)==len(b),"Unexpected length")
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(b,(float,int)):
        close(a,b)
    else:
        check(a==b,"Mismatched metadata")


if __name__=="__main__":
    main()
