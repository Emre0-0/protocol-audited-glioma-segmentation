"""Prepare private verification inputs and small supplemental tables; never publish."""
import csv
import hashlib
import json
import shutil
import sys
import zipfile
import os
from pathlib import Path
import numpy as np

out = Path(os.environ["MRI_AUDIT_WORK"]).resolve()/"round2_review"
rev = out.parent
project = Path(sys.argv[1])
exp = project/"experiments"
regions = "WT TC NETC SNFH ET RC".split()
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def write(p, vals):
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=vals[0]); w.writeheader();w.writerows(vals)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

fixed=[]
for f in range(5):
    r,=[x for x in rows(rev/f"fixed_epoch_fold{f}/paired_summary.csv") if x["region"]=="six-region mean" and x["metric"]=="LesionWise_Score_Dice"]
    fixed.append(dict(fold=f,**r))
write(out/"fixed_checkpoints.csv",fixed)
def keyed(p):
    a=rows(p)
    d={x["case_id"]:x for x in a}
    assert len(d)==len(a)
    return d
base=keyed(exp/"grouped_delta_roi_v1/official_metrics/baseline/case_metrics_official.csv")
med=keyed(exp/"grouped_mednext_ensemble_v9/official_metrics_mednext_best/case_metrics_official.csv")
assert base.keys()==med.keys() and len(base)==223
keys=sorted(base)
sid=[c.rsplit("-",1)[0] for c in keys]
sub,idx=np.unique(sid,return_inverse=True)
v=np.array([float(base[c]["ET_GT_Complete_Volume"]) for c in keys])
assert all(float(med[c]["ET_GT_Complete_Volume"])==t for c,t in zip(keys,v))
cut=np.quantile(v[v>0],.25)
groups=[(v>0)&(v<=cut),v>cut]
w=np.random.default_rng(20260808).multinomial(len(sub),np.ones(len(sub))/len(sub),size=10000)
res=[]
for name,model in [("ResEnc",base),("MedNeXt",med)]:
    pts=[]; boots=[]; parts={}
    for label,subset in zip(("low","remaining_positive"),groups):
        sums=[]
        for field in ["TP","FN"]:
            vals=[float(model[c]["ET_Num_"+field]) for c in keys]
            t=np.bincount(idx[subset],weights=np.asarray(vals)[subset],minlength=len(sub))
            sums.append(t)
        num,fn=sums
        den=num+fn
        parts.update({label+"_scans":int(subset.sum()),label+"_subjects":int(len(set(idx[subset]))),
                      label+"_TP":int(num.sum()),label+"_FN":int(fn.sum())})
        pts.append(num.sum()/den.sum())
        with np.errstate(divide="ignore",invalid="ignore"):boots.append((w@num)/(w@den))
    lo,hi=np.nanpercentile(boots[0]-boots[1],[2.5,97.5])
    res.append(dict(pipeline=name,cutoff=cut,**parts,low_sens=pts[0],remaining_sens=pts[1],delta=pts[0]-pts[1],lo=lo,hi=hi))
write(out/"within_pipeline.csv",res)

# This package contains identifier-linked derivatives. Keep it out of the public release.
priv=out/"private_staging"
priv.mkdir(exist_ok=True)
lock=exp/"final_locked_test_v1"
model,inf,rel=[lock/n for n in ("frozen_model_manifest.json","inference_lock.json","test_label_release_manifest.json")]
def read(p):return json.loads(p.read_bytes())
assert sha(model)==read(inf)["model_manifest_sha256"].lower()
assert sha(inf)==read(rel)["inference_lock_sha256"].lower()
assert read(model)["frozen_at_utc"]<read(inf)["frozen_at_utc"]<read(rel)["released_at_utc"]
for p in (model,inf,rel):shutil.copyfile(p,priv/p.name)
core=["LesionWise_Score_Dice","LesionWise_Score_HD95","Num_TP","Num_FN","Num_FP","GT_Complete_Volume"]
prot=project/"processed/brats_subject_grouped_protocol_v1"
splits=read(prot/"splits_final.json")
official=[];lesions=[];lookup={}
v0=keyed(exp/"final_locked_test_v1/reproduced_validation/official_metrics/et_cc_topology_guard_specialist_nonrc_reproduced/case_metrics_official.csv")
for fold,s in enumerate(splits):
    baseline=base if not fold else keyed(exp/f"grouped_fivefold_cv_v11/fold_{fold}/official_metrics/case_metrics_official.csv")
    assert set(s["val"])==baseline.keys()
    if not fold:assert baseline.keys()==v0.keys()
    for c in sorted(baseline):
        assert c not in lookup
        lookup[c]=fold
        cache=rev/"raw_empty_cache"/(c+".json")
        counts=read(cache) if cache.exists() else None
        rec=read(rev/f"specialist_crossfit/paired_fusion/fold_{fold}/official_scores/{c}.json") if fold else None
        for region,labs in zip(regions,[(1,2,3),(1,3),(1,),(2,),(3,),(4,)]):
            row=dict(case_id=c,fold=fold,region=region)
            for k in core:
                row["baseline_"+k]=baseline[c][region+"_"+k]
                if k!="GT_Complete_Volume":
                    row["fusion_"+k]=rec["v2"][region][k] if fold else v0[c][region+"_"+k]
            if not float(row["baseline_GT_Complete_Volume"]):assert counts is not None
            row["baseline_raw_empty_if_reference_absent"]=(int(sum(counts[i] for i in labs)==0) if not float(row["baseline_GT_Complete_Volume"]) else "")
            official.append(row)
        copies=[read(p) for nm in ("et_rows","et_native_reverse") if (p:=rev/nm/(c+".json")).exists()]
        assert copies and all(sorted(x)==sorted(copies[0]) for x in copies)
        for j,(vol,hit) in enumerate(copies[0]):
            lesions.append(dict(case_id=c,fold=fold,within_scan_row=j+1,eligible_ET_voxels=vol,baseline_detected=hit))
assert len(lookup)==1155 and len(official)==6930 and len(lesions)==1082
write(priv/"oof_by_scan_region.csv",official)
write(priv/"eligible_et_by_lesion.csv",lesions)
shutil.copyfile(prot/"splits_final.json",priv/"splits_final.json")
files=sorted(p for p in priv.iterdir() if p.is_file() and p.name!="SHA256SUMS.txt")
(priv/"SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files))
with zipfile.ZipFile(out/"PRIVATE_NOT_FOR_PUBLIC_UPLOAD.zip","w",zipfile.ZIP_DEFLATED) as z:
    for p in [*files,priv/"SHA256SUMS.txt"]:z.write(p,p.name)
print(res)
