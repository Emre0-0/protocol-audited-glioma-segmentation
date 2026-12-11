"""Decompose the scan-weighted official score without changing its denominator."""
import csv
import io
import sys
import zipfile
import os
from pathlib import Path
import numpy as np

out=Path(os.environ["MRI_AUDIT_WORK"]).resolve()
with zipfile.ZipFile(sys.argv[1]) as z:
    def read(suffix):
        path,=[n for n in z.namelist() if n.endswith("/"+suffix)]
        return list(csv.DictReader(io.StringIO(z.read(path).decode("utf-8-sig"))))
    folds=[read(("grouped_delta_roi_v1/official_metrics/baseline" if i==0 else f"grouped_fivefold_cv_v11/fold_{i}/official_metrics")+"/case_metrics_official.csv") for i in range(5)]
    pooled=sum(folds,[])
    assert len({r["case_id"] for r in pooled})==len(pooled)==1155
    sets={"oof":pooled,**{f"fold{i}":rows for i,rows in enumerate(folds)}}
    sets.update({arm:read(f"final_locked_test_v1/official_metrics/{arm}/case_metrics_official.csv") for arm in ("baseline","frozen_v2")})
    original={r["metric"]:float(r["mean"]) for r in read("statistics/grouped_oof_summary.csv")}
    with (out/"hd95_decomposition.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("set,region,scans,official_mm,fn_contribution_mm,fp_contribution_mm,matched_contribution_mm,penalty_fraction,mean_per_matched_lesion_mm".split(","))
        for group,rows in sets.items():
            for k in ("WT","TC","NETC","SNFH","ET","RC"):
                arr=lambda col:np.array([float(r[k+"_"+col]) for r in rows])
                t,n,p,h=map(arr,("Num_TP","Num_FN","Num_FP","LesionWise_Score_HD95"))
                d=t+n+p
                assert np.all(h[d==0]==0)
                miss,extra=[337*x/np.maximum(d,1) for x in (n,p)]
                matched=h-miss-extra
                assert np.all(matched>=-1e-8) and np.allclose(matched[t==0],0,atol=1e-8)
                if group=="oof":
                    assert np.isclose(h.mean(),original[k+"_LesionWise_Score_HD95"])
                w.writerow([group,k,len(rows),h.mean(),miss.mean(),extra.mean(),matched.mean(),(miss+extra).mean()/h.mean(),(matched*d).sum()/t.sum()])
