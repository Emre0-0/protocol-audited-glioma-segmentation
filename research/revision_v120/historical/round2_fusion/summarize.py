"""Summaries from paired scan-level records. Exact tests use patients, not visits."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from audit import OUT, REG
d=pd.read_csv(OUT/'paired.csv',float_precision='round_trip')
s=pd.read_csv(OUT/'standalone.csv',float_precision='round_trip')
d=d.merge(s,on=['case','fold','patient'],validate='one_to_one')
assert len(d)==1350
h=d[d.fold=='holdout']
o=d[d.fold!='holdout']
assert (len(o),o.patient.nunique(),len(h),h.patient.nunique())==(1155,521,195,92)
for arm in ('b','v'):
    d[arm+'six']=d[[arm+r for r in REG]].mean(axis=1)
strata=[]
flips=[]
det=[]
for scope,sub in [('OOF',d[d.fold!='holdout']),('holdout',d[d.fold=='holdout'])]+list(d[d.fold!='holdout'].groupby('fold')):
    absent=sub.volume==0
    eligible=sub.bTP+sub.bFN>0
    assert not (absent & eligible).any()
    for name,group in [('all',sub),('positive',sub[~absent]),('negative',sub[absent]),('eligible_positive',sub[eligible]),('positive_ineligible',sub[~absent & ~eligible])]:
        if group.empty: continue
        for metric in ('ET','six'):
            b=group['b'+metric].mean()
            v=group['v'+metric].mean()
            strata.append(dict(scope=scope,stratum=name,metric=metric,scans=len(group),patients=group.patient.nunique(),baseline=b,fusion=v,delta=v-b,specialist=group.sET.mean() if metric=='ET' else None))
    neg=sub[absent]
    assert neg[['bET','vET']].isin([0,1]).all().all()
    for b in [0,1]:
        for v in [0,1]:
            g=neg[(neg.bET==b)&(neg.vET==v)]
            flips.append(dict(scope=scope,baseline=b,fusion=v,scans=len(g),patients=g.patient.nunique()))
    for arm,name in [('b','baseline'),('s','specialist'),('v','fusion')]:
        tp,fn,fp=sub[[arm+k for k in ('TP','FN','FP')]].sum()
        det.append(dict(scope=scope,arm=name,scans=len(sub),patients=sub.patient.nunique(),TP=tp,FN=fn,FP=fp,sensitivity=tp/(tp+fn),precision=tp/(tp+fp),F1=2*tp/(2*tp+fp+fn),ET_Dice=sub[arm+'ET'].mean()))
sparse=[]
for reg in REG+['ET_negative']:
    g=h if reg!='ET_negative' else h[h.volume==0]
    key=reg.split('_')[0]
    delta=g['v'+key]-g['b'+key]
    changed=delta!=0
    subj=delta.groupby(g.patient).mean()
    n=(subj!=0).sum()
    sparse.append(dict(region=reg,scans=len(g),patients=g.patient.nunique(),changed_scans=changed.sum(),changed_patients=g[changed].patient.nunique(),scans_up=(delta>0).sum(),scans_down=(delta<0).sum(),patients_net_up=(subj>0).sum(),patients_net_down=(subj<0).sum(),mean_delta=delta.mean(),patient_sign_test_p=binomtest((subj>0).sum(),n).pvalue if n else None))
for k,rows in [('strata',strata),('negative_transitions',flips),('detection',det),('holdout_changes',sparse)]:
    pd.DataFrame(rows).to_csv(OUT/(k+'.csv'),index=False)
ref=pd.read_csv(OUT.parent/'specialist_crossfit/paired_pooled.csv')
for r,key in [('six-region mean','six'),('ET','ET')]:
    target=ref[(ref.region==r)&(ref.metric=='Dice')].iloc[0]
    actual=next(x for x in strata if (x['scope'],x['stratum'],x['metric'])==('OOF','all',key))
    assert all(abs(target[k]-actual[k])<1e-12 for k in ('baseline','delta'))

# Same baseline predictions, two denominators; no uncertainty interval on the difference.
positive=o[o.volume>0]
cut=positive.volume.quantile(.1)
low=positive[positive.volume<=cut]
eligible=low[low.bTP+low.bFN>0]
assert (len(low),len(eligible))==(84,64)
pd.DataFrame([dict(cutoff_voxels=cut,positive_scans=len(low),eligible_scans=len(eligible),
                   positive_mean=low.bET.mean(),eligible_mean=eligible.bET.mean(),
                   denominator_difference=eligible.bET.mean()-low.bET.mean())]).to_csv(OUT/'denominator_check.csv',index=False)
for group,expected in [(o,(836,816)),(h,(154,152))]:
    assert ((group.volume>0).sum(),(group.bTP+group.bFN>0).sum())==expected
    assert not ((group.volume==0)&(group.bTP+group.bFN>0)).any()
for k in ('TP','FP','FN'):
    rr=ref[(ref.region=='ET')&(ref.metric==k)].iloc[0]
    assert (o['b'+k].sum(),o['v'+k].sum())==(rr.baseline,rr.v2)
for fold,g in o.groupby('fold'):
    prev=pd.read_csv(OUT.parent/'specialist_crossfit'/('paired_'+fold+'.csv'))
    for key,region in [('ET','ET'),('six','six-region mean')]:
        current=next(x for x in strata if (x['scope'],x['stratum'],x['metric'])==(fold,'all',key))
        line=prev[(prev.region==region)&(prev.metric=='Dice')].iloc[0]
        assert np.allclose([current['baseline'],current['fusion']],[line.baseline,line.v2],rtol=0,atol=1e-12)
    assert int(line.scans)==len(g) and int(line.patients)==g.patient.nunique()
for cohort in ('holdout','OOF'):
    entries=[x for x in strata if x['scope']==cohort and x['metric']=='ET']
    total=next(x for x in entries if x['stratum']=='all')
    parts=[x for x in entries if x['stratum'] in ('negative','positive')]
    assert total['scans']==sum(x['scans'] for x in parts)
    for arm in ('baseline','fusion','specialist'):
        assert abs(total[arm]-sum(x['scans']*x[arm] for x in parts)/total['scans'])<1e-12

