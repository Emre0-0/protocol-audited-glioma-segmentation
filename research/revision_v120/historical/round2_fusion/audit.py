"""Run from MRI_revision: .venv/Scripts/python -B round2_fusion/audit.py"""
import csv
import json
import hashlib
import sys
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import nibabel as nib
from et_score import crop, grouped, score

OUT = Path(os.environ["MRI_AUDIT_WORK"]).resolve()/"round2_fusion"
X = OUT.parent/'specialist_crossfit'
P = Path(os.environ["MRI_PROJECT"]).resolve()
E = P/'experiments'
H = E/'final_locked_test_v1'
REG = 'WT TC NETC SNFH ET RC'.split()
D = 'LesionWise_Score_Dice'
def js(p): return json.loads(p.read_bytes())
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    out = {r['case_id']:r for r in rows}
    assert len(out)==len(rows)
    return out
def dump(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare():
    assignments=table(P/'processed/brats_subject_grouped_protocol_v1/case_assignments.csv')
    splits=js(P/'processed/nnunet_preprocessed/Dataset503_BraTS2024Grouped4Ch/splits_final.json')
    gt=X/'preprocessed/Dataset503_BraTS2024Grouped4Ch/gt_segmentations'
    truth=js(X/'validation_reference_hashes.json')
    cases=[]
    jobs=[]
    for fold in [1,2,3,4,0,'holdout']:
        if fold=='holdout':
            t=table(H/'test_case_metrics_paired.csv')
            base={c:{k[:-9]:v for k,v in r.items() if k.endswith('_baseline')} for c,r in t.items()}
            fusion={c:{k[:-6]:v for k,v in r.items() if k.endswith('_final')} for c,r in t.items()}
            bd,sd,gd=H/'predictions/baseline',H/'predictions/specialist',H/'private_test_labels'
            lock=js(H/'inference_lock.json')['prediction_sha256']
            hashes={c+'.nii.gz':v for c,v in lock['specialist'].items()}
        else:
            raw=E/(f'grouped_fivefold_cv_v11/fold_{fold}/official_metrics' if fold else 'grouped_delta_roi_v1/official_metrics/baseline')
            base=table(raw/'case_metrics_official.csv')
            assert set(base)==set(splits[fold]['val'])
            ids=lambda keys:{assignments[c]['subject_id'] for c in keys}
            assert ids(base).isdisjoint(ids(splits[fold]['train']))
            gd=gt
            if fold:
                folder=X/'paired_fusion'/f'fold_{fold}'
                bd=folder/'archived_baseline'
                sd=X/'best_validation'/f'fold_{fold}'/'validation'
                hashes=js(sd.parent/'prediction_manifest.json')['predictions']
                fusion={}
                assert {x.stem for x in (folder/'official_scores').glob('*.json')}==set(base)
                for c in base:
                    rec=js(folder/'official_scores'/f'{c}.json')
                    prov=rec['provenance']
                    assert (prov['case'],prov['fold'],prov['subject'])==(c,fold,assignments[c]['subject_id'])
                    assert all(float(base[c][r+'_'+k])==v for r,m in rec['baseline'].items() for k,v in m.items())
                    fusion[c]={r+'_'+k:v for r,m in rec['v2'].items() for k,v in m.items()}
            else:
                bd=P/Path(js(raw/'metadata.json')['prediction_dir']).relative_to(os.environ["MRI_RECORDED_PROJECT_ROOT"])
                sd=P/js(P/'research/final_locked_test_v1/config.json')['frozen_candidate']['specialist_validation_dir']
                assert 'nnUNetTrainer_BraTSRegionAware120__' in str(sd)
                hashes={}
                fusion=table(H/'reproduced_validation/official_metrics/et_cc_topology_guard_specialist_nonrc_reproduced/case_metrics_official.csv')
        assert set(base)==set(fusion)=={p.name[:-7] for p in sd.glob('*.nii.gz')},sd
        for c,b in sorted(base.items()):
            v=fusion[c]
            row=dict(case=c,patient=assignments[c]['subject_id'],fold=fold,volume=float(b['ET_GT_Complete_Volume']))
            for arm,t in [('b',b),('v',v)]:
                for r in REG: row[arm+r]=float(t[r+'_'+D])
                for k in ('TP','FN','FP'): row[arm+k]=int(float(t['ET_Num_'+k]))
            assert row['bTP']+row['bFN']==row['vTP']+row['vFN']
            assert row['volume']==int(assignments[c]['label_3_voxels'])
            cases.append(row)
            n=c+'.nii.gz'
            jobs.append((row,gd/n,bd/n,sd/n,hashes.get(n),truth.get(c)))
    assert len(cases)==len({r['case'] for r in cases})==1350
    assert len({(r['patient'],r['fold']) for r in cases})==613
    return cases,jobs

def run(job):
    r,*paths,sp_hash,gt_hash=job
    for p,h in [(paths[2],sp_hash),(paths[0],gt_hash)]:
        if h: assert digest(p)==h.lower(),p
    imgs=[nib.load(p) for p in paths]
    assert all(i.shape==imgs[0].shape and np.allclose(i.affine,imgs[0].affine,atol=1e-4) and tuple(i.header.get_zooms())==(1,1,1) for i in imgs),r['case']
    arrays=[np.asanyarray(i.dataobj) for i in imgs]
    boxes=[crop(a) for a in arrays]
    box=tuple(slice(min(t.start for t in ts),max(t.stop for t in ts)) for ts in zip(*boxes))
    g,b,s=[grouped(a[box],i!=0) for i,a in enumerate(arrays)]
    observed=score(g,b)
    expected=[r[k] for k in ('volume','bTP','bFN','bFP','bET')]
    assert np.allclose(observed,expected,atol=1e-12,rtol=0),(r['case'],observed,expected)
    vol,tp,fn,fp,d=score(g,s)
    assert tp+fn==r['bTP']+r['bFN']
    return dict(case=r['case'],patient=r['patient'],fold=r['fold'],sTP=tp,sFN=fn,sFP=fp,sET=d)
if __name__=='__main__':
    rows,jobs=prepare()
    dump('paired.csv',rows)
    with ThreadPoolExecutor(max_workers=8) as ex:
        results=[]
        for result in ex.map(run,jobs):
            results.append(result)
            if len(results)%100==0: print(len(results),flush=True)
    dump('standalone.csv',results)

