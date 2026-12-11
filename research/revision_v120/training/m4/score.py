"""CPU-only official fold-0 scoring: +120 final versus archived baseline best."""
import argparse,csv,os,sys,tempfile
from pathlib import Path
from run import HERE,ROOT,X,DS,PLAN,PRE,read,write,require,sha
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np
np.Inf=np.inf
VENDOR=Path(__file__).resolve().parents[4]/'research/vendor/BraTS-2024-Metrics'
SCORER='3826004ac62cd13ee9c910c8be683702c9716051da1595acccbd96595f970cc2'
R='WT TC NETC SNFH ET RC'.split()
KEYS='LesionWise_Score_Dice LesionWise_Score_HD95 Num_TP Num_FN Num_FP'.split()
def official(pred,gt):
    require(sha(VENDOR/'metrics_GLI.py')==SCORER,'Scorer mismatch')
    sys.path.insert(0,str(VENDOR))
    from metrics_GLI import get_LesionWiseResults
    old=os.getcwd()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        try:
            os.chdir(tmp)
            frame,_=get_LesionWiseResults(pred.as_posix(),gt.as_posix(),'BraTS-GLI')
        finally: os.chdir(old)
    frame=frame.set_index('Labels').loc[R,KEYS]
    require(frame.shape==(6,5) and np.isfinite(frame.to_numpy()).all(),'Incomplete region scores')
    return frame.to_dict(orient='index')
def main(test):
    ids=sorted(read(PRE/'splits_final.json')[0]['val'])
    require(len(set(ids))==223 and len({c.rsplit('-',1)[0] for c in ids})==103,'Wrong cohort')
    # Official scores from the exact archived baseline masks, not a replay of best.
    project=Path(os.environ["MRI_PROJECT"]).resolve()
    with (project/'experiments/grouped_delta_roi_v1/official_metrics/baseline/case_metrics_official.csv').open(encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
    baseline={r['case_id']:r for r in data}
    require(len(data)==223 and set(baseline)==set(ids),'Wrong baseline comparator')
    truth=read(X/'validation_reference_hashes.json')
    run=ROOT/'round2_training/m4/run'
    fold=run/'results'/DS/('M4Baseline120__'+PLAN+'__3d_fullres/fold_0')
    if test:
        ids=[ids[0]]
    else:
        meta=read(run/'validated.json')
        require(meta['final_sha256']==sha(fold/'checkpoint_final.pth') and meta['recipe_sha256']==sha(run/'recipe.json'),'Stale validation')
        require(set(meta['predictions'])=={c+'.nii.gz' for c in ids},'Incomplete predictions')
        cache=run/'official_scores'
        cache.mkdir(exist_ok=True)
    rows=[]
    for c in ids:
        n=c+'.nii.gz'
        gt=PRE/'gt_segmentations'/n
        require(sha(gt)==truth[c],'Incorrect GT: '+c)
        pred=ROOT/'fixed_epoch_pilot/reference'/n if test else fold/'validation'/n
        ph=sha(pred)
        expected={r:{k:float(baseline[c][r+'_'+k]) for k in KEYS} for r in R}
        if test:
            actual=official(pred,gt)
            require(all(abs(expected[r][k]-actual[r][k])<1e-10 for r in R for k in KEYS),'Baseline smoke parity failure')
            write(ROOT/'round2_training/m4/score_cpu_check.json',dict(case=c,scorer=SCORER,prediction_sha256=ph,reference_sha256=truth[c],matched_metrics=30))
            return
        require(ph==meta['predictions'][n],'Changed prediction: '+c)
        identity=dict(case=c,pred=ph,reference=truth[c],scorer=SCORER)
        dst=cache/(c+'.json')
        if not dst.exists(): write(dst,dict(identity=identity,metrics=official(pred,gt)))
        rec=read(dst)
        require(rec['identity']==identity,'Stale score record')
        rows.append((expected,rec['metrics']))
    out=[]
    for i,name in enumerate(('baseline_best','baseline_plus120_final')):
        arm=[v[i] for v in rows]
        mean=lambda r,k:float(np.mean([t[r][k] for t in arm]))
        entry={r+'_Dice':mean(r,KEYS[0]) for r in R}
        entry['six_region_Dice']=float(np.mean(list(entry.values())))
        entry.update({r+'_HD95':mean(r,KEYS[1]) for r in R})
        tp,fn,fp=[sum(t['ET'][k] for t in arm) for k in KEYS[2:]]
        entry.update(ET_TP=tp,ET_FN=fn,ET_FP=fp,ET_F1=2*tp/(2*tp+fn+fp),ET_sensitivity=tp/(tp+fn),ET_precision=tp/(tp+fp))
        out.append(entry)
    write(run/'fold0_summary.json',dict(scans=223,patients=103,source_checkpoint_epoch=245,extra_epochs=120,
          baseline_best=out[0],baseline_plus120_final=out[1],paired_delta={k:out[1][k]-v for k,v in out[0].items()}))
    import subprocess
    subprocess.run([sys.executable,'-B',str(HERE.parents[1]/'scoring/paired_m4.py')],check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    main(p.parse_args().check)

