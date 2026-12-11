"""Independent full-volume, unmodified vendor checks, one ET-positive case per fold."""
import os
import sys
import tempfile
from audit import OUT,P,js,prepare,run,dump,digest
import numpy as np
np.Inf=np.inf
vendor=P/'research/vendor/BraTS-2024-Metrics'
assert digest(vendor/'metrics_GLI.py')=='3826004ac62cd13ee9c910c8be683702c9716051da1595acccbd96595f970cc2'
sys.path.insert(0,str(vendor))
from metrics_GLI import get_LesionWiseResults
if __name__=='__main__':
    rows,jobs=prepare()
    checked=[]
    for fold in [0,1,2,3,4,'holdout']:
        j=next(j for j in jobs if j[0]['fold']==fold and j[0]['bTP'] and j[0]['bFN'])
        record=run(j)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            old=os.getcwd()
            try:
                os.chdir(tmp)
                frame,_=get_LesionWiseResults(j[3].as_posix(),j[1].as_posix(),'BraTS-GLI')
            finally: os.chdir(old)
        et=frame.set_index('Labels').loc['ET']
        for k in ('TP','FN','FP'): assert record['s'+k]==et['Num_'+k]
        assert abs(record['sET']-et['LesionWise_Score_Dice'])<1e-12
        checked.append(record)
        dump('vendor_checks.csv',checked)
        print(fold,record,flush=True)

