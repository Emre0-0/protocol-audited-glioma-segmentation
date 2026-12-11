"""One isolated M1 run. The queue invokes this in a fresh process for each arm."""
import hashlib
import json
import os
import random
import shutil
import sys
import types
from pathlib import Path

def main():
    root=Path(os.environ["MRI_AUDIT_WORK"]).resolve()
    project=Path(__file__).resolve().parents[3]
    seed=int(sys.argv[1]); name=sys.argv[2]
    assert seed in (20261205,20261206,20261207) and name in ("clean","exposed")
    arm=root/"round2_training/m1"/f"seed_{seed}"/name
    js=lambda p:json.loads(p.read_bytes())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    old=js(root/"fold0_overlap_single_run/training/exposed/initialization.json")
    for k in ("matched_overlap_design.json","fold0_overlap_single_run/cohort.json"):
        assert sha(root/k)==old["pipeline_sha256"][k]
    pre=root/"specialist_crossfit/preprocessed"
    ds="Dataset503_BraTS2024Grouped4Ch"
    design=js(root/"matched_overlap_design.json")
    coh=js(root/"fold0_overlap_single_run/cohort.json")
    split_path=pre/ds/"splits_final.json"
    assert sha(split_path)==design["split_sha256"]
    orig=js(split_path)[0]
    tr=sorted(orig["train"] if name=="clean" else coh["train"])
    val=sorted(coh["validation_monitor"])
    swapped={v["added"] for v in design["swaps"]}
    assert len(tr)==len(set(tr))==932 and len(val)==183 and not set(val)&set(tr)
    assert set(val)==set(orig["val"])-swapped and len(swapped)==40
    assert len({v.rsplit("-",1)[0] for v in tr})==418
    assert set(coh["train"])-set(orig["train"])==swapped
    plans=js(root/"fixed_epoch_pilot/model/plans.json")
    dataset=js(root/"fixed_epoch_pilot/model/dataset.json")
    conf=plans["configurations"]["3d_fullres"]
    for v in set(tr)|set(val):
        for ext in (".b2nd","_seg.b2nd",".pkl"):
            assert (pre/ds/conf["data_identifier"]/(v+ext)).is_file(),v
    assert shutil.disk_usage(root).free>18*2**30
    trainer=project/"research/grouped_fivefold_cv_v11/trainer.py"
    assert sha(trainer)==old["trainer_source_sha256"]
    arm.mkdir(parents=True,exist_ok=True)
    os.environ.update(nnUNet_preprocessed=str(pre),nnUNet_raw=str(root/"specialist_crossfit/raw"),
        nnUNet_results=str(arm/"results"),nnUNet_compile="false",nnUNet_n_proc_DA="4",
        OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    import numpy as np
    import torch
    sys.path.insert(0,str(trainer.parent))
    from trainer import nnUNetTrainer_GroupedCV250Duty80 as Trainer
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    plans["continue_training"]=(arm/"initialization.json").exists()
    t=Trainer(plans,"3d_fullres",0,dataset,torch.device("cuda"))
    t.do_split=types.MethodType(lambda self:(tr.copy(),val.copy()),t)
    t.initialize()
    expected=old["verified_against_original_debug"]
    for k,v in expected.items():
        got=type(t.network).__name__ if k=="network" else ("4" if k=="dataloader_train.num_processes" else str(getattr(t,k)))
        assert got==v,(k,got,v)
    assert t.gpu_duty_cycle_target==.80
    h=hashlib.sha256()
    for n,v in sorted(t.network.state_dict().items()):
        h.update(n.encode()+b"\0");h.update(v.detach().cpu().contiguous().numpy().tobytes())
    init=dict(seed=seed,initial_network_sha256=h.hexdigest(),arm=name,training=tr,evaluation=val,recipe=expected)
    ip=arm/"initialization.json"
    if ip.exists():assert js(ip)==init
    else:ip.write_text(json.dumps(init,sort_keys=True))
    if name=="exposed":
        clean=js(arm.parent/"clean/initialization.json")
        assert clean["initial_network_sha256"]==h.hexdigest() and clean["evaluation"]==val
    folder=Path(t.output_folder)
    assert folder.resolve().is_relative_to(arm.resolve())
    final=folder/"checkpoint_final.pth"
    if not final.exists():
        last=folder/"checkpoint_latest.pth"
        if last.exists():t.load_checkpoint(str(last))
        print(f"BEGIN seed={seed} arm={name} epoch={t.current_epoch} hash={h.hexdigest()}",flush=True)
        t.run_training()
    state=torch.load(final,map_location="cpu",weights_only=False)
    assert state["current_epoch"]==250 and len(state["logging"]["train_losses"])==250
    (arm/"completed.json").write_text(json.dumps(dict(checkpoint=str(final),epoch=250,sha256=sha(final))))

if __name__ == "__main__":
    from run_lock import exclusive
    with exclusive(Path(os.environ["MRI_AUDIT_WORK"])):
        main()
