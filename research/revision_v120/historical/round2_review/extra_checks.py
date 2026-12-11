import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
root=Path(sys.argv[1]); out=Path(os.environ["MRI_AUDIT_WORK"]).resolve()/"round2_review"
regs="WT TC NETC SNFH ET RC".split()
def read(path): return pd.read_csv(path).set_index("case_id",verify_integrity=True)
def scores(path): return read(root/"experiments"/path/"case_metrics_official.csv")
split=read(root/"_archive_inspect/eda_outputs/eda_outputs/brats2024_split.csv")
subject=lambda ids: ids.str.rsplit("-",n=1).str[0]
training=subject(split.index[split.split=="train"]).value_counts()
old=scores("nnunet_ensemble_5seed_official_brats2024_metrics")
oof=pd.read_csv(out/"private_staging/oof_by_scan_region.csv")
base=oof.groupby("case_id").baseline_LesionWise_Score_Dice.mean()
idx=old.index.intersection(base.index)
assert len(idx)==175
y=old.loc[idx,[r+"_LesionWise_Score_Dice" for r in regs]].mean(axis=1).values-base[idx].values
ids=subject(idx); visits=idx.str.rsplit("-",n=1).str[-1].astype(int).to_numpy()-100
X=np.column_stack([np.ones(len(idx)),ids.map(training).fillna(0),visits])
b=np.linalg.lstsq(X,y,rcond=None)[0]; u=X*(y-X@b)[:,None]
G=len(set(ids)); N,K=X.shape
S=pd.DataFrame(u).groupby(ids).sum().to_numpy(); B=np.linalg.inv(X.T@X)
se=np.sqrt(np.diag(B@(S.T@S)@B)*G/(G-1)*(N-1)/(N-K))
ci=t.ppf(.975,G-1)*se
pd.DataFrame(dict(term=["intercept","siblings","visit_order"],estimate=b,lower=b-ci,upper=b+ci,subjects=G,scans=N)).to_csv(out/"historical_dose.csv",index=False)
a=scores("final_locked_test_v1/official_metrics/baseline"); f=scores("final_locked_test_v1/official_metrics/frozen_v2").loc[a.index]
assert len(a)==195
changed=[]
for r in regs:
    m=r+"_LesionWise_Score_Dice"; z=f[m]-a[m]
    for g,sel in [("all",np.ones(len(z),bool)),("ET absent",a["ET_GT_Complete_Volume"]==0)]:
        v=z[sel]; v=v[abs(v)>1e-10]
        changed.append([r,g,len(v),len(set(subject(v.index))),sum(v>0),sum(v<0)])
pd.DataFrame(changed,columns=["region","group","changed_scans","changed_subjects","higher","lower"]).to_csv(out/"secondary_changed.csv",index=False)
