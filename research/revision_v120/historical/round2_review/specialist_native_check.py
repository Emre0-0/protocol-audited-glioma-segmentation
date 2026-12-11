"""Audit native validation summaries independently of fusion and lesion-wise scoring."""
import os
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
here=Path(os.environ["MRI_AUDIT_WORK"]).resolve()/"round2_review"
project=Path(sys.argv[1])
split=json.loads((here/"private_staging/splits_final.json").read_bytes())
frozen=json.loads((project/"research/final_locked_test_v1/config.json").read_bytes())
with (here/"private_staging/oof_by_scan_region.csv").open() as f:
    truth={r["case_id"]:int(float(r["baseline_GT_Complete_Volume"])) for r in csv.DictReader(f) if r["region"]=="ET"}
seen=set();data=[];values=[]
for i,s in enumerate(split):
    d=(project/frozen["frozen_candidate"]["specialist_validation_dir"] if i==0 else
       here.parent/"specialist_crossfit/best_validation"/f"fold_{i}"/"validation")
    summary=(d/"summary.json").read_bytes()
    obj=json.loads(summary); rows=obj["metric_per_case"]
    ids=set(s["val"])
    assert not seen&ids and len(rows)==len(ids) and {p.name[:-7] for p in d.glob("*.nii.gz")}==ids
    native=[]
    for r in rows:
        name=Path(r["prediction_file"]).name
        cid=name.removesuffix(".nii.gz")
        assert cid in ids and cid not in seen
        seen.add(cid)
        m=r["metrics"]["3"];assert m["n_ref"]==truth[cid] and m["TP"]+m["FN"]==truth[cid]
        den=2*m["TP"]+m["FP"]+m["FN"]
        dice=2*m["TP"]/den if den else np.nan
        assert np.isclose(dice,m["Dice"],equal_nan=True)
        native.append(dice)
    mean=np.nanmean(native); assert np.isclose(mean,obj["mean"]["3"]["Dice"])
    data.append(dict(fold=i,scans=len(native),defined=int(np.isfinite(native).sum()),native_voxel_ET_Dice=float(mean),summary_sha256=hashlib.sha256(summary).hexdigest()))
    values.extend(native)
assert seen==set(truth) and len(seen)==1155
report=dict(metric="Native nnU-Net per-scan voxel Dice for ET, with jointly empty scans excluded. NOT official lesion-wise Dice.",folds=data,pooled_scans=len(values),pooled_defined=int(np.isfinite(values).sum()),pooled=float(np.nanmean(values)))
(here/"specialist_native_verified.json").write_text(json.dumps(report,indent=2))
print(report["pooled_scans"],report["pooled_defined"],report["pooled"])
