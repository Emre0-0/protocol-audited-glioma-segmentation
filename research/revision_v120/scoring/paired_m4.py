"""Patient-clustered comparison on fold 0; --check uses only preexisting arms."""
import os
import argparse
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(os.environ["MRI_AUDIT_WORK"]).resolve()/"round2_training"
ROOT=HERE.parent
REGIONS="WT TC NETC SNFH ET RC".split()
def load_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def arm_array(rows,prefix):
    return np.array([[float(r[prefix+"ET"]),float(r[prefix+"TP"]),float(r[prefix+"FN"]),float(r[prefix+"FP"])] for r in rows])
def summarize(raw, totals):
    dice,tp,fn,fp=raw.T
    return np.column_stack([dice/totals,tp/(tp+fn),tp/(tp+fp),2*tp/(2*tp+fp+fn)])
def main(check):
    split=json.loads((ROOT/"specialist_crossfit/preprocessed/Dataset503_BraTS2024Grouped4Ch/splits_final.json").read_bytes())[0]
    ids=sorted(split["val"])
    def sorted_rows(name):
        rows=[r for r in load_csv(ROOT/"round2_fusion"/name) if r["fold"]=="0"]
        assert sorted(r["case"] for r in rows)==ids
        return sorted(rows,key=lambda r:r["case"])
    paired=sorted_rows("paired.csv")
    spec=sorted_rows("standalone.csv")
    subjects,ix=np.unique([c.rsplit("-",1)[0] for c in ids],return_inverse=True)
    assert (len(ids),len(subjects))==(223,103)
    variants=dict(baseline=arm_array(paired,"b"),specialist=arm_array(spec,"s"),fusion=arm_array(paired,"v"))
    if not check:
        run=HERE/"m4/run"
        summary=json.loads((run/"fold0_summary.json").read_bytes())
        assert (summary["scans"],summary["extra_epochs"])==(223,120)
        rows=[]
        for c in ids:
            r=json.loads((run/"official_scores"/(c+".json")).read_bytes())
            assert r["identity"]["case"]==c
            rows.append([r["metrics"]["ET"][k] for k in ("LesionWise_Score_Dice","Num_TP","Num_FN","Num_FP")])
        variants["baseline_plus120"]=np.array(rows)
        assert np.isclose(variants["baseline_plus120"][:,0].mean(),summary["baseline_plus120_final"]["ET_Dice"])
    n=len(subjects); w=np.random.default_rng(20261205).multinomial(n,np.full(n,1/n),size=10000)
    w=np.vstack((np.ones(n,int),w))
    counts=w@np.bincount(ix)
    metrics={}
    for name,v in variants.items():
        assert np.isfinite(v).all() and np.array_equal(v[:,1]+v[:,2],variants["baseline"][:,1]+variants["baseline"][:,2])
        agg=np.zeros((n,4)); np.add.at(agg,ix,v)
        metrics[name]=summarize(w@agg,counts)
    expected={r["arm"]:r for r in load_csv(ROOT/"round2_fusion/detection.csv") if r["scope"]=="0"}
    keys=["ET_Dice","sensitivity","precision","F1"]
    for name,r in expected.items():
        assert np.allclose(metrics[name][0],[float(r[k]) for k in keys],rtol=0,atol=1e-12)
    if check:
        print("PASS: 223 scans, 103 subjects; all 12 original endpoint values matched")
        return
    results=[]
    for a,b in [("baseline_plus120","baseline"),("specialist","baseline_plus120"),
                ("fusion","baseline_plus120"),("fusion","specialist")]:
        delta=metrics[a]-metrics[b]
        for j,k in enumerate(keys):
            lo,hi=np.quantile(delta[1:,j],[.025,.975])
            results.append(dict(metric=k,arm=a,comparator=b,estimate=delta[0,j],lower95=lo,upper95=hi))
    dest=Path(os.environ["MRI_AUDIT_OUTPUT"])/"m4_paired_et_contrasts.json"
    tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(dict(scans=223,subjects=103,bootstrap_draws=10000,seed=20261205,
        arms={name:dict(zip(keys,metrics[name][0])) for name in metrics},
        counts={name:dict(zip(("TP","FN","FP"),map(int,variants[name][:,1:].sum(axis=0)))) for name in metrics},
        interpretation="Exploratory; subject sampling conditional on these trained models, not training variability.",
        results=results),indent=2,allow_nan=False));tmp.replace(dest)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--check",action="store_true");main(p.parse_args().check)
