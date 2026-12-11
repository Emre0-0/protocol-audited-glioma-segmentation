"""Separate reference-positive scans and pre-threshold lesion detail from official eligibility."""
import csv
import io
import json
import sys
import zipfile
import os
from pathlib import Path
import numpy as np

with zipfile.ZipFile(sys.argv[1]) as z:
    def read(rel):
        key,=[k for k in z.namelist() if k.endswith("/"+rel)]
        return list(csv.DictReader(io.StringIO(z.read(key).decode("utf-8-sig"))))
    subjects={r["case_id"]:r["subject_id"] for r in read("brats_subject_grouped_protocol_v1/case_assignments.csv") if r["protocol_partition"]=="development"}
    rows=[]
    for f in range(5):
        prefix=f"grouped_fivefold_cv_v11/fold_{f}/official_metrics" if f else "grouped_delta_roi_v1/official_metrics/baseline"
        rows.extend(read(prefix+"/case_metrics_official.csv"))
assert len(rows)==len(subjects)==1155 and {r["case_id"] for r in rows}==set(subjects)
summary=[]
patients,index=np.unique([subjects[r["case_id"]] for r in rows],return_inverse=True)
assert len(patients)==521
draws=np.random.default_rng(20260808).integers(len(patients),size=(10000,len(patients)))
weights=np.array([np.bincount(d,minlength=len(patients)) for d in draws])
for region in ("WT","TC","NETC","SNFH","ET","RC"):
    def col(name): return np.array([float(r[region+"_"+name]) for r in rows])
    volume,detail,tp,fn,fp,dice=map(col,("GT_Complete_Volume","lesion_detail_rows","Num_TP","Num_FN","Num_FP","LesionWise_Score_Dice"))
    eligible=tp+fn
    assert np.all(detail>=eligible) and np.all(detail[volume==0]==0)
    assert np.all(detail[volume>0]>=1)
    pos=volume>0
    groups=[("all",np.ones_like(pos)),("positive_lowest_decile",pos&(volume<=np.quantile(volume[pos],.1))),
            ("positive_lowest_quartile",pos&(volume<=np.quantile(volume[pos],.25)))]
    for name,g in groups:
        no_elig=g & pos & (eligible==0)
        assert np.all(dice[no_elig & (fp==0)]==1) and np.all(dice[no_elig & (fp>0)]==0)
        def scanmean(mask):
            counts=np.bincount(index,weights=mask.astype(float),minlength=len(patients))
            sums=np.bincount(index,weights=np.where(mask,dice,0),minlength=len(patients))
            den=weights@counts
            assert den.min()>0
            return sums.sum()/counts.sum(),(weights@sums)/den
        rawmean,rawboot=scanmean(g&pos)
        eligmean,eligboot=scanmean(g&(eligible>0))
        ci=np.percentile(eligboot,[2.5,97.5])
        diffci=np.percentile(eligboot-rawboot,[2.5,97.5])
        none=g&(eligible>0)&(tp==0)
        some=g&(tp>0)&(fn>0)
        all_found=g&(tp>0)&(fn==0)
        assert np.array_equal(none.astype(int)+some+all_found,(g&(eligible>0)).astype(int))
        assert fn[none].sum()+fn[some].sum()==fn[g].sum()
        summary.append(dict(region=region,group=name,scans=int(g.sum()),reference_positive=int((g & pos).sum()),
                            positive_but_no_eligible=int(no_elig.sum()),scored_perfect_despite_positive_but_no_eligible=int((no_elig & (fp==0)).sum()),
                            prethreshold_reference_components=int(detail[g].sum()),eligible_reference_lesions=int(eligible[g].sum()),
                            reference_components_excluded=int((detail[g]-eligible[g]).sum()),
                            eligible_scans=int((g&(eligible>0)).sum()),
                            eligible_patients=len(set(index[g&(eligible>0)])),
                            scans_no_eligible_lesion_detected=int(none.sum()),
                            scans_some_but_not_all_detected=int(some.sum()),
                            scans_all_eligible_detected=int(all_found.sum()),
                            missed_lesions_in_complete_misses=int(fn[none].sum()),
                            missed_lesions_in_partial_misses=int(fn[some].sum()),
                            dice_positive=rawmean,dice_eligible=eligmean,
                            eligible_lower95=ci[0],eligible_upper95=ci[1],
                            eligible_minus_positive=eligmean-rawmean,
                            difference_lower95=diffci[0],difference_upper95=diffci[1]))
out=Path(__file__).with_name("reference_eligibility.csv")
with out.open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
print(json.dumps([r for r in summary if r["region"]=="ET"],indent=2))
