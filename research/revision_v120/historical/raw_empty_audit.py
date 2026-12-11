"""Count truly empty region masks BEFORE scorer filtering, restricted to OOF cases."""
import csv,gzip,io,json,sys,zipfile
from collections import defaultdict
import os
from pathlib import Path
import nibabel as nib
import numpy as np

root=Path(os.environ["MRI_AUDIT_WORK"]).resolve()
drive=Path(sys.argv[1])
cache=root/"raw_empty_cache"
cache.mkdir(exist_ok=True)
downloads=Path(os.environ["MRI_ARCHIVE_DIR"])
regions={"WT":[1,2,3],"TC":[1,3],"NETC":[1],"SNFH":[2],"ET":[3],"RC":[4]}
needed={}
with zipfile.ZipFile(next(downloads.glob("BrainMRI*004.zip"))) as z:
    def read(s):
        k,=[k for k in z.namelist() if k.endswith("/"+s)]
        return z.read(k)
    for f in range(5):
        prefix=f"grouped_fivefold_cv_v11/fold_{f}/official_metrics/" if f else "grouped_delta_roi_v1/official_metrics/baseline/"
        folder=Path(json.loads(read(prefix+"metadata.json"))["prediction_dir"]).relative_to(os.environ["MRI_RECORDED_PROJECT_ROOT"]).as_posix()
        for r in csv.DictReader(io.StringIO(read(prefix+"case_metrics_official.csv").decode("utf-8-sig"))):
            c=r["case_id"]
            assert c not in needed
            needed[c]=(folder+"/"+c+".nii.gz",r)
assert len(needed)==1155
lookup={path:c for c,(path,_) in needed.items()}
locations={}
for arc in sorted(downloads.glob("*.zip")):
    with zipfile.ZipFile(arc) as z:
        for p in z.infolist():
            key=p.filename.partition("/")[2]
            if key in lookup:
                locations[lookup[key]]=arc,p.filename
summary=defaultdict(lambda:[0,0,0,0])
positive_volumes=[float(r["ET_GT_Complete_Volume"]) for _,r in needed.values() if float(r["ET_GT_Complete_Volume"])>0]
limits=dict(all=float("inf"),lowest_decile=np.quantile(positive_volumes,.1),lowest_quartile=np.quantile(positive_volumes,.25))
miss_types={k:[0,0,0] for k in limits}
for c,(rel,r) in sorted(needed.items(),key=lambda item:item[0] not in locations):
    absent=[k for k in regions if float(r[k+"_GT_Complete_Volume"])==0]
    complete_miss=float(r["ET_Num_TP"])==0 and float(r["ET_Num_FN"])>0
    if not absent and not complete_miss:continue
    saved=cache/(c+".json")
    if saved.exists():counts=json.loads(saved.read_text())
    else:
        if c in locations:
            arc,key=locations[c]
            with zipfile.ZipFile(arc) as z:
                im=nib.Nifti1Image.from_bytes(gzip.decompress(z.read(key)))
        else: im=nib.load(drive/rel)
        a=np.asarray(im.dataobj)
        assert np.issubdtype(a.dtype,np.integer) and 0<=a.min()<=a.max()<=4
        counts=np.bincount(a.ravel(),minlength=5).tolist()
        tmp=saved.with_suffix(".tmp");tmp.write_text(json.dumps(counts));tmp.replace(saved)
    if complete_miss:
        nonempty=counts[3]>0
        counted=float(r["ET_Num_FP"])>0
        assert nonempty or not counted
        for k,limit in limits.items():
            if float(r["ET_GT_Complete_Volume"])<=limit:
                miss_types[k][int(nonempty)+int(counted)]+=1
    for k in absent:
        n=sum(counts[j] for j in regions[k])
        perfect=float(r[k+"_LesionWise_Score_Dice"])==1
        assert n>0 or perfect,(c,k)
        row=summary[k]
        row[0]+=1;row[1]+=int(n==0);row[2]+=int(n>0 and perfect);row[3]+=int(not perfect)
csvpath=root/"raw_empty_counts.csv"
with csvpath.open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["region","reference_absent","raw_prediction_empty","raw_nonempty_but_scores_perfect","scored_false_positive"])
    for k in regions:
        row=summary[k];assert sum(row[1:])==row[0]
        w.writerow([k,*row])
print(csvpath.read_text())
assert [sum(v) for v in miss_types.values()]==[36,23,35]
with (root/"et_unmatched_scan_masks.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["scan_burden_group","raw_et_empty","raw_et_nonempty_no_counted_fp","raw_et_nonempty_counted_fp"])
    w.writerows((k,*v) for k,v in miss_types.items())
print(miss_types)
