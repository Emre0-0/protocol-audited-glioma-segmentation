"""Fold-0 duration-matched baseline-loss refinement. Default: CPU check only."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ["MRI_AUDIT_WORK"]).resolve()
WORK=ROOT/"round2_training/m4"
WORK.mkdir(parents=True,exist_ok=True)
X=ROOT/'specialist_crossfit'
DS='Dataset503_BraTS2024Grouped4Ch'
PLAN='nnUNetResEncUNet10p5GBPlans'
PLANFILE=ROOT/'fixed_epoch_pilot/model/plans.json'
PRE=X/'preprocessed'/DS
CK=ROOT/'fixed_epoch_pilot/model/fold_0/checkpoint_best.pth'
START='d75038eb1fe563d04fb19b955bc7b3380eca09abacbd81dfc9c238505cafaa70'
TRAINED_RUNNER='2f80d30214a047c91e69ae58773b97294e800d516a7c50efcb88c7eaf458625c'
TRAINED_FINAL='e2314efadb19a4406eec2efef8001b66a5400d738d88d238519f52639f190d62'
SEED=20261205
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(p.read_bytes())
def write(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2,sort_keys=True))
    tmp.replace(p)
def inputs():
    h={'checkpoint':sha(CK),'split':sha(PRE/'splits_final.json'),'plans':sha(PLANFILE),
       'dataset':sha(PRE/'dataset.json'),'trainer':sha(X/'trainer_source/trainer.py'),
       'losses':sha(X/'trainer_source/losses.py')}
    expected=[START,'6545c6c03469753a0bf6c470e6532cfb5a57a78ab3786b10d45bbc7df57e7eac',
              '8a5ff20900da81149466ce793a9ac6474ea33644f53784ee197d72851829687e',
              '6cb7b96d324ea5df19b1db0d6f734dd1f2b418d56d7af014fbea535f554fa252',
              '4a3db9ba936bfb5cc8404d8fb8fde7f2827377391b0c253dbf0fc5db6e7eb1df','a3e5812859222bba40d7712597fc7a858928806076023a93ed78d07a703af2a3']
    require(list(h.values())==expected,f'Input hash mismatch: {h}')
    require(read(ROOT/'fixed_epoch_pilot/model/dataset.json')==read(PRE/'dataset.json'),'Label schema changed')
    split=read(PRE/'splits_final.json')[0]
    tr,va=map(set,(split['train'],split['val']))
    require((len(tr),len(va),len(tr|va))==(932,223,1155),'Unexpected split')
    pts=lambda g:{c.rsplit('-',1)[0] for c in g}
    require(not pts(tr)&pts(va) and len(pts(va))==103,'Unexpected patients')
    cache=PRE/'nnUNetPlans_3d_fullres'
    names={p.name for p in cache.iterdir()}
    for c in tr|va:
        require(all(c+k in names for k in ('.pkl','.b2nd','_seg.b2nd')),f'Missing development data: {c}')
    require(all((PRE/'gt_segmentations'/(c+'.nii.gz')).is_file() for c in va),'Missing validation labels')
    return dict(inputs=h,seed=SEED,epochs=120,train_scans=932,validation_scans=223,control_sha256=sha(HERE/'model.py'),
                runner_sha256=sha(Path(__file__)))
def execute(mode,base):
    import random
    import numpy as np
    import torch
    from importlib.metadata import version
    import model
    cfg=inputs()
    cfg['versions']={n:version(n) for n in ('nnunetv2','torch','dynamic-network-architectures')}
    state=base/'recipe.json'
    if mode in ('start','check'):
        require(not any(base.iterdir()),'Existing run; never overwrite it')
        write(state,cfg)
    else:
        saved_cfg=read(state)
        if mode=='validate' and saved_cfg.get('runner_sha256')==TRAINED_RUNNER:
            require(sha(WORK/'run_trained_2f80d30214a0.py')==TRAINED_RUNNER,'Archived training runner changed')
            require(saved_cfg==dict(cfg,runner_sha256=TRAINED_RUNNER),'Training data, model or recipe changed')
        else:
            require(saved_cfg==cfg,'Run recipe changed')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(1)
    device='cpu' if mode=='check' else 'cuda'
    if device=='cuda': require(torch.cuda.is_available(),'CUDA unavailable')
    plan=read(PLANFILE)
    conf=plan['configurations']['3d_fullres']
    require(plan['plans_name']==PLAN and (conf['batch_size'],conf['patch_size'],conf['data_identifier'])==(2,[128,192,128],'nnUNetPlans_3d_fullres'),'Not the baseline plan')
    plan['continue_training']=mode=='resume'
    t=model.M4Baseline120(plan,'3d_fullres',0,read(PRE/'dataset.json'),torch.device(device))
    fold=Path(t.output_folder)
    require(fold.is_relative_to(base) and fold.name=='fold_0','Unsafe output path')
    require((t.num_epochs,t.num_iterations_per_epoch,t.num_val_iterations_per_epoch,t.initial_lr)==(120,250,50,.001),'Training budget mismatch')
    actual=t.do_split()
    split=read(PRE/'splits_final.json')[0]
    require(all(set(x)==set(split[k]) for x,k in zip(actual,('train','val'))),'Loader split mismatch')
    final=fold/'checkpoint_final.pth'
    latest=fold/'checkpoint_latest.pth'
    best=fold/'checkpoint_best.pth'
    if mode in ('resume','validate'):
        if mode=='resume': require(not final.exists(),'Training is complete')
        else: require(final.is_file(),'Train to epoch 120 before validation')
        p=latest if mode=='resume' else final
        require(p.is_file(),f'Missing {p}; do not fall back to a selected best for resume')
        ck=torch.load(p,map_location='cpu',weights_only=False)
        require(ck['trainer_name']=='M4Baseline120' and ck['init_args']['fold']==0 and 0<=ck['current_epoch']<=120,'Wrong checkpoint')
        if mode=='validate': require(ck['current_epoch']==120 and len(ck['logging']['train_losses'])==120,'Incomplete final')
        if mode=='validate' and saved_cfg['runner_sha256']==TRAINED_RUNNER:
            require(sha(p)==TRAINED_FINAL,'Different final checkpoint from the completed training')
        del ck
        t.load_checkpoint(str(p))
        if mode=='validate':
            tag={'final_sha256':sha(final),'recipe_sha256':sha(state),'validation_reader_sha256':cfg['runner_sha256']}
            identity=base/'validation_input.json'
            if identity.exists(): require(read(identity)==tag,'Validation weights changed')
            else:
                require(not (fold/'validation').exists(),'Unidentified validation output')
                write(identity,tag)
            t.perform_actual_validation(False)
            val=fold/'validation'
            require({p.name[:-7] for p in val.glob('*.nii.gz')}==set(split['val']),'Incomplete validation')
            write(base/'validated.json',dict(**tag,predictions={p.name:sha(p) for p in val.glob('*.nii.gz')}))
            return
    else:
        t.initialize()
        saved=torch.load(CK,map_location='cpu',weights_only=False)
        net=getattr(t.network,'_orig_mod',t.network)
        current=net.state_dict()
        old=saved['network_weights']
        heads=[k for k in current if '.seg_layers.' in k]
        rest=[k for k in current if k not in heads]
        require(saved['current_epoch']==245 and saved['trainer_name']=='nnUNetTrainer_250epochs','Wrong baseline source')
        require(heads and rest and current.keys()==old.keys(),'Incomplete baseline state')
        net.load_state_dict(old,strict=True)
        restored=net.state_dict()
        require(all(torch.equal(restored[k].detach().cpu(),old[k]) for k in current),'Baseline transfer mismatch')
        require(not t.optimizer.state and t.current_epoch==0,'Fresh optimization required')
        if mode=='check':
            require(type(t.loss.loss).__name__=='DC_and_CE_loss','Expected baseline Dice + CE')
            lrs=[]
            for i in (0,60,119,120):
                t.lr_scheduler.step(i)
                lrs.append(t.optimizer.param_groups[0]['lr'])
            require(lrs[0]==.001 and lrs[0]>lrs[1]>lrs[2]>lrs[3]==0,'Invalid LR schedule')
            t.current_epoch=6
            t.save_checkpoint(str(latest))
            t.current_epoch=0
            t.load_checkpoint(str(latest))
            require(t.current_epoch==7,'Resume epoch round-trip failed')
            write(WORK/'cpu_check.json',dict(**cfg,device='cpu',source_epoch=saved['current_epoch'],head_tensors=len(heads),
                  transferred_tensors=len(current),lr_at_0_60_119_120=lrs,plan=PLAN,batch=2,primary='checkpoint_final.pth',restored_epoch=t.current_epoch,loss=type(t.loss.loss).__name__,
                  optimizer=type(t.optimizer).__name__,scheduler=type(t.lr_scheduler).__name__,optimizer_steps=0))
            return
        del old,saved,current,restored
        t.current_epoch=-1
        t.save_checkpoint(str(latest))
        t.current_epoch=0
    t.run_training()
    require(final.is_file() and best.is_file(),'Training did not finish')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('check','start','resume','validate'),default='check',nargs='?')
    a=p.parse_args()
    if a.mode=='check': os.environ['CUDA_VISIBLE_DEVICES']='-1'
    if a.mode=='validate': os.environ['nnUNet_def_n_proc']='2'
    os.environ.update(nnUNet_preprocessed=str(PRE.parent),nnUNet_raw=str(X/'raw'),nnUNet_compile='false',
                      nnUNet_n_proc_DA='4',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    sys.path.insert(0,str(X/'trainer_source'))
    with contextlib.ExitStack() as stack:
        if a.mode=='check': base=Path(stack.enter_context(tempfile.TemporaryDirectory(dir=WORK)))
        else:
            sys.path.insert(0,str(HERE.parent))
            from run_lock import exclusive
            stack.enter_context(exclusive(ROOT))
            base=WORK/'run'
            base.mkdir(exist_ok=True)
        os.environ['nnUNet_results']=str(base/'results')
        execute(a.mode,base)

