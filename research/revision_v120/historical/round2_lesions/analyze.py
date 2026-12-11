"""Run with MRI_revision/.venv/Scripts/python -B round2_lesions/analyze.py."""
import ast, csv, hashlib, io, json, os, shutil, tempfile, zipfile
import os
from pathlib import Path
OUT = Path(os.environ["MRI_AUDIT_WORK"]).resolve()/"round2_lesions"
ROOT = OUT.parent
os.environ["MPLCONFIGDIR"] = str(OUT / ".mpl")
import numpy as np
import pandas as pd
import cc3d
import nibabel as nib
from scipy import ndimage as nd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

download = Path(os.environ["MRI_ARCHIVE_DIR"]).resolve()
archive = download/"BrainMRI_Latest_SubjectDisjoint_Release_20260925-004.zip"
z = zipfile.ZipFile(archive)
def read(s):
    n, = [k for k in z.namelist() if k.endswith("/"+s)]
    return z.read(n)
def table(s):
    return pd.read_csv(io.BytesIO(read(s)))
def save(df, name):
    df.to_csv(OUT/(name+".csv"), index=False)
splits = json.loads(read("Dataset503_BraTS2024Grouped4Ch/splits_final.json"))
dev = table("brats_subject_grouped_protocol_v1/case_assignments.csv").query("protocol_partition=='development'").set_index("case_id")
frames, pred_dirs = [], []
for f in range(5):
    base = ("grouped_delta_roi_v1/official_metrics/baseline" if f==0 else f"grouped_fivefold_cv_v11/fold_{f}/official_metrics")
    a = table(base+"/case_metrics_official.csv").assign(fold=f)
    assert set(a.case_id)==set(splits[f]["val"])
    pred_dirs.append(Path(json.loads(read(base+"/metadata.json"))["prediction_dir"]).relative_to(os.environ["MRI_RECORDED_PROJECT_ROOT"]).as_posix())
    frames.append(a)
a = pd.concat(frames).set_index("case_id")
a["subject"] = dev.subject_id
assert a.index.is_unique and set(a.index)==set(dev.index) and len(a)==1155
assert a.subject.nunique()==521 and a.groupby("subject").fold.nunique().max()==1
regions = "WT TC NETC SNFH ET RC".split()
dice=[]
for fold,df in [("pooled",a),*a.groupby("fold")]:
    for reg in regions:
        s=df.filter(like=reg+"_").copy()
        # Explicit column names prevent TC/NETC substring collisions.
        t,n,p,d,v=[df[reg+"_"+k] for k in ("Num_TP","Num_FN","Num_FP","LesionWise_Score_Dice","GT_Complete_Volume")]
        D=t+n+p
        total=d*D
        assert ((total>=0)&(total<=t+1e-8)).all() and (d[D==0]==1).all()
        g=t+n>0
        dice.append([fold,reg,len(df),int((v>0).sum()),int(g.sum()),int(t.sum()),d.mean(),d[v>0].mean(),d[g].mean(),total.sum()/t.sum()])
save(pd.DataFrame(dice,columns="fold region scans annotated eligible_scans matched_lesions all_Dice annotated_Dice eligible_Dice matched_Dice".split()),"regional_dice")
fig5=[]
for r in pd.read_csv(ROOT/"submitted_fig5_volumes.csv").itertuples():
    s=a.loc[r.case]
    scores=[s[k+"_LesionWise_Score_Dice"] for k in regions]
    assert np.isclose(np.mean(scores),r.six_region_dice)
    for k,d in zip(regions,scores):
        t,n,p=[int(s[k+"_Num_"+i]) for i in ("TP","FN","FP")]
        fig5.append([r.selection,r.case,s.fold,k,s[k+"_GT_Complete_Volume"],t,n,p,d,t+n+p==0])
save(pd.DataFrame(fig5,columns="selection case fold region voxels TP FN FP Dice convention_one".split()),"fig5_audit")

# Use the actual archive functions for the label-order-sensitive cross-tissue merges.
source=read("research/vendor/BraTS-2024-Metrics/metrics_GLI.py")
funcs={"get_touching_labels","relabel_nifti_image","combine_lesions_RC"}
tree=ast.parse(source)
tree.body=[v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name in funcs]
ns=dict(os=os,shutil=shutil,nib=nib,np=np,generate_binary_structure=nd.generate_binary_structure,binary_dilation=nd.binary_dilation)
exec(compile(tree,"archived_metrics_GLI","exec"),ns)
struct=nd.generate_binary_structure(3,2)
parts={}
for file in download.glob("BR-*.zip"):
    with zipfile.ZipFile(file) as part:
        for name in part.namelist():
            rel=name.partition("/")[2]
            if rel.startswith(pred_dirs[0]+"/") and rel.endswith(".nii.gz"):
                parts[rel]=(file,name)
def grouped(mask,i):
    # Preserve scipy output memory order (as in the full-volume scorer).
    tissue=mask==i
    return cc3d.connected_components(nd.binary_dilation(tissue,structure=struct,iterations=3 if i==3 else 5),connectivity=26)*tissue
def recover(c,s,tmp):
    f=int(s.fold)
    filename=c+".nii.gz"
    gt=ROOT/"specialist_crossfit/preprocessed/Dataset503_BraTS2024Grouped4Ch/gt_segmentations"/filename
    assert hashlib.sha256(gt.read_bytes()).hexdigest()==json.loads((ROOT/"specialist_crossfit/reference_volume_checks"/(c+".json")).read_bytes())["reference_sha256"]
    img=nib.load(gt)
    assert np.allclose(img.header.get_zooms(),1)
    mask=np.asarray(img.dataobj)
    # Include every relevant tissue, plus the entire grouping halo.
    coords=np.where((mask==1)|(mask==3)|(mask==4))
    box=tuple(slice(max(0,v.min()-6),v.max()+7) for v in coords)
    crop=mask[box]
    paths=[]
    for i in (4,3,1):
        path=str(tmp/f"label{i}.nii.gz")
        nib.save(nib.Nifti1Image(grouped(crop,i).astype(np.int32),np.eye(4)),path)
        paths.append(path)
    ns["combine_lesions_RC"](*paths)
    ref=np.asarray(nib.load(tmp/"label4_combined.nii.gz").dataobj)
    ids,counts=np.unique(ref[ref>0],return_counts=True)
    assert len(ids)==s.RC_lesion_detail_rows and counts.sum()==s.RC_GT_Complete_Volume,c
    mixed=s.RC_Num_TP>0 and s.RC_Num_FN>0
    if mixed:
        pred=ROOT/"specialist_crossfit/paired_fusion"/f"fold_{f}"/"archived_baseline"/filename
        if pred.is_file():
            assert hashlib.sha256(pred.read_bytes()).hexdigest()==json.loads((pred.parent.parent/"baseline_sha256.json").read_bytes())[filename]
        else:
            part,name=parts[pred_dirs[f]+"/"+filename]
            pred=tmp/"prediction.nii.gz"
            with zipfile.ZipFile(part) as zz:
                pred.write_bytes(zz.read(name))
        im=nib.load(pred)
        assert im.shape==img.shape and np.allclose(im.affine,img.affine)
        # Merging surviving prediction IDs cannot alter the binary hit test.
        labels=grouped(np.asarray(im.dataobj),4)
        keep=np.bincount(labels.ravel())>20
        keep[0]=False
        near=nd.binary_dilation(keep[labels],structure=struct,iterations=5)[box]
    return [(int(v),int(np.any(near[ref==i]) if mixed else s.RC_Num_TP>0)) for i,v in zip(ids,counts) if v>20]

records=[]
with tempfile.TemporaryDirectory(dir=OUT) as tmp:
    for c,s in a.iterrows():
        for k,threshold in [("RC",20),("ET",10)]:
            tp,fn,vol,detail=[int(s[k+"_"+field]) for field in ("Num_TP","Num_FN","GT_Complete_Volume","lesion_detail_rows")]
            if k=="ET":
                copies=[json.loads(path.read_bytes()) for folder in ("et_rows","et_native_reverse") if (path:=ROOT/folder/(c+".json")).exists()]
                rows=copies[0]
                assert all(sorted(x)==sorted(rows) for x in copies)
                method="existing_ET_records"
            elif not tp+fn:
                rows=[]
            elif detail==1:
                rows=[(vol,tp)]
                method="single_reference_group"
            else:
                rows=recover(c,s,Path(tmp))
                method="mask_grouping_and_match" if tp and fn else "mask_grouping_uniform_outcome"
            assert len(rows)==tp+fn and sum(h for v,h in rows)==tp and all(v>threshold and h in (0,1) for v,h in rows),c
            assert detail-len(rows)<=vol-sum(v for v,h in rows)<=threshold*(detail-len(rows)),c
            records.extend([k,c,s.subject,s.fold,v,h,method] for v,h in rows)
les=pd.DataFrame(records,columns="region case subject fold volume_mm3 hit source".split())
save(les,"eligible_lesions")
stats=[]; coverage=[]
edges=[10,32,100,316,1000,3162,10000,31623,100000,316228]
for k in ("RC","ET"):
    data=les[les.region==k]
    assert data.volume_mm3.max()<=edges[-1]
    fig,ax=plt.subplots(figsize=(8,4.8),layout="constrained")
    for fold,sub in [(i,data[data.fold==i]) for i in range(5)]+[("pooled",data)]:
        df=a if fold=="pooled" else a[a.fold==fold]
        ref=int((df[k+"_Num_TP"]+df[k+"_Num_FN"]).sum())
        assert len(sub)==ref and sub.hit.sum()==df[k+"_Num_TP"].sum()
        coverage.append([k,fold,len(df),sub.case.nunique(),sub.subject.nunique(),ref,len(sub),sub.hit.sum()])
        xs=[]; ys=[]
        for lo,hi in zip(edges,edges[1:]):
            b=sub[(sub.volume_mm3>lo)&(sub.volume_mm3<=hi)]
            x=b.volume_mm3.median(); y=b.hit.mean()
            stats.append([k,fold,max(lo,20 if k=="RC" else 10),hi,len(b),b.hit.sum(),len(b)-b.hit.sum(),b.subject.nunique(),x,y])
            xs.append(x);ys.append(y)
        ax.plot(xs,ys,"o-",label=str(fold) if fold=="pooled" else f"Fold {fold}",color="black" if fold=="pooled" else None,alpha=1 if fold=="pooled" else .6,lw=2.5 if fold=="pooled" else 1,ms=5 if fold=="pooled" else 3)
    ax.set(xscale="log",ylim=(-.04,1.04),xlabel="Individual grouped reference volume (template mm3, log scale)",ylabel="Recall (detected / eligible)",title=f"{k}: observed out-of-fold lesion detection by volume")
    ax.grid(alpha=.2);ax.legend(ncols=3)
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"{k}_recall_by_volume.{ext}",dpi=200)
    plt.close(fig)
save(pd.DataFrame(stats,columns="region fold lower_exclusive upper_inclusive eligible detected missed subjects median_volume_mm3 recall".split()),"recall_bins")
save(pd.DataFrame(coverage,columns="region fold oof_scans eligible_scans eligible_subjects expected_lesions included_lesions detected".split()),"fold_coverage")
print("All scan-level counts, volume bounds, cohort membership and fold totals verified.")
