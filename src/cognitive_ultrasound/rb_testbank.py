"""Frozen autonomous score trajectory for uncut test. Only sparse observations and states persist."""
import sys
from pathlib import Path
from time import perf_counter as clock
import torch
import numpy as np
from .rb_cohort import (SEAL,READER,WEIGHT,SHA,PREFIX,read_json,digest,sha256,
                        atomic_json,table,report_bundle)
from .rb_live import StudentFlow,Strategy,Reader,stream,timing,configure,load,environment,SCORE
from .fusion_final import checked,CHOICE,sparse,artifact,locked,fetch,bind,commit_array
from .student_protocol import frames_for
from .fusion_eval import fingerprint
from .rb_metrics import measure_frames
from .phase3_readout import raw
from .recon_bank import windows

REF="flow-student-belief-fusion-final-1978859"
REFERENCE="4f3c2c6cd4c6dc4d27c96fe830a65e48395488e609f8f1a4475901b68fbac72c"


def history(out,data):
    old=out.parent/REF
    ref=read_json(old/"model_run.json")
    root,base,c,v=locked(out,data)
    names=c["groups"]["test"]
    if (len(names)!=len(set(names)) or len(names)!=500 or digest(ref)!=REFERENCE
        or ref["choice"]!=list(CHOICE) or ref["names"]!=digest(names)
        or ref["teacher"]!=digest(c) or ref["f0"]!=WEIGHT or ref["seed"]!=c["seed"]
        or set(names)&set(c["groups"]["train"]+v["cases"]) or
        sum(c["files"][n]["count"] for n in names)!=88167):
        raise ValueError("test lock")
    return old,root,base,c,names,ref


def frozen(out,arm,seed,job,expected):
    parent=out.parent/f"{PREFIX}mem-{arm}-{seed}-{job}"
    sel=read_json(parent/"selected.json")
    rec=read_json(parent/"complete.json")["members"]
    lock=read_json(parent/"model_run.json")
    weights=parent/sel["file"]
    if (any(sha256(parent/k)!=rec[k] for k in ("selected.json","model_run.json","curve.csv"))
        or sel["signature"]!=digest(lock) or lock["arm"]!=arm or lock["seed"]!=seed
        or lock["trajectories"]!=SEAL or lock["epochs"]!=72 or lock["first"]!=24
        or sel["sha"]!=expected or sha256(weights)!=expected):
        raise ValueError("wrong source model")
    return weights,sel


def models(out,base,device):
    net,head=StudentFlow("a-large",stable=True),Strategy("score")
    if sha256(base/"selected.pt")!=WEIGHT or sha256(out.parent/SCORE/"selected.pt")!=SHA:raise ValueError("weights")
    net.load_state_dict(load(base/"selected.pt")["model"])
    head.load_state_dict(load(out.parent/SCORE/"selected.pt"))
    for m in (net,head):m.to(device).eval().requires_grad_(False)
    return net,head


def evaluate(x,y,m,cold):
    # Shared first frame as in the native baseline. Save reader-only first-frame statistics too.
    q=measure_frames(np.concatenate([x[:1],x]),np.concatenate([y[:1],y]),np.concatenate([m[:1],m]))
    first=q[0]
    y=y.copy()
    y[0]=np.where(m[0,None],x[0],cold)
    q[0]=measure_frames(x[:2][::-1],y[:2][::-1],m[:2][::-1])[0]
    if any(r["actual_lines"]!=14 or r["observed_max_error"]!=0 for r in q):raise ValueError("projection")
    diff=np.abs(np.diff(y-x,axis=0)).mean((1,2))
    row=dict(frames=len(x),reader_first_psnr=first["psnr"],cold_psnr=q[0]["psnr"],
             lines=14,projection=0)
    for key in ("psnr","ssim","mae","unobserved_mae","mse"):
        v=np.array([r[key] for r in q])
        row["reader_all_"+key]=(v[1:].sum()+first[key])/len(v)
        for name,s in slices(len(v)).items():row[name+"_"+key]=v[s].mean()
    for name,s in slices(len(x)).items():row[name+"_temporal_mae"]=diff[s.start:s.stop-1].mean()
    if not np.isfinite(list(row.values())).all():raise ValueError("metrics")
    return row


def slices(n):
    return dict(all=slice(0,n),warm=slice(1,n),lag1=slice(1,n-1),common=slice(1,n-2),tail=slice(n-16,n))


def pack(x,y,z,m):
    if z.shape!=(len(x),4,56,112) or not np.isfinite(z).all():raise ValueError("chart")
    v=sparse(x[...,None],m)[...,0]
    np.testing.assert_array_equal(v,y)
    return dict(z=z,mask=m,observed=v.transpose(0,2,1)[m].reshape(len(x),14,112))


def unpack(x,f):
    z,m=f["z"],f["mask"]
    y=sparse(x[...,None],m)[...,0]
    np.testing.assert_array_equal(f["observed"],y.transpose(0,2,1)[m].reshape(len(x),14,112))
    if z.shape!=(len(x),4,56,112) or not np.isfinite(z).all():raise ValueError("states")
    return dict(z=z,mask=m,y=y,label=x)


def finish(out,rows,files):
    if ([r["case"] for r in rows]!=list(range(500)) or sum(r["frames"] for r in rows)!=88167
            or any(r["projection"]!=0 or r["lines"]!=14 for r in rows)):raise ValueError("test coverage")
    table(out/"cases.csv",rows)
    report_bundle(out,["model_run.json","device.json","cases.csv","run.json",*files])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("TEST_READ_OK",len(rows),88167,flush=True)


def main(out,data):
    start=clock()
    old,root,base,c,names,ref=history(out,data)
    device=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    atomic_json(out/"device.json",environment(device))
    net,head=models(out,base,device)
    path,sel=frozen(out,"bfmem",811,2017792,READER)
    reader=Reader("bfmem").to(device)
    reader.load_state_dict(load(path))
    reader.eval()
    lock=dict(revision=(out/"revision.txt").read_text().strip(),reference=REFERENCE,reader=READER,
        cases=digest(names),seed="online",test=500,frames=88167,score=SHA,f0=WEIGHT,arm="bfmem",
        train_seed=811,epoch=sel["epoch"],particles=4,nfe=2,precision="FP32",cold="shared CASL")
    bind(out,lock)
    rows,index=[],[]
    for i,n in enumerate(names):
        path=out/"states"/f"{i:03}.npz"
        stamp=digest([lock,i,c["files"][n]])
        if not path.with_suffix(".json").exists():
            x,_,cold,_,_,src=checked(root,base,c,data,n,ref)
            parent=artifact(old,"action","test",n)
            archived=fetch(parent,src)
            prev=read_json(parent.with_suffix(".json"))
            init=[torch.as_tensor(v[None],device=device) for v in (
                cold["resume_posterior_samples"][...,-1],cold["mask"],cold["measurement"][...,0])]
            y,m,z,t,prep,wall=stream(net,head,reader,torch.as_tensor(x[...,0],device=device),init,n)
            np.testing.assert_array_equal(np.packbits(m,axis=1),archived["bits"])
            obs=sparse(x,m)
            if raw(obs)!=prev["observed"]:raise ValueError("test observations")
            first=cold["prediction"][...,0]
            row=dict(case=i,**evaluate(x[...,0],y,m,first),**timing(t,prep,wall))
            commit_array(path,pack(x[...,0],obs[...,0],z,m),source=stamp,row=row,mask=raw(m),
                         action=prev["sha256"],cold=raw(first),fm=raw(z))
        r=read_json(path.with_suffix(".json"))
        if r["source"]!=stamp or sha256(path)!=r["sha256"]:raise ValueError("resume")
        rows.append(r["row"])
        index.append({k:r[k] for k in ("sha256","mask","cold","fm","action","source")})
        if i<2 or (i+1)%16==0:print("TEST_LIVE",i+1,round(clock()-start,1),flush=True)
    atomic_json(out/"index.json",index)
    atomic_json(out/"run.json",dict(wall_s=clock()-start,index=digest(index),matches1978859=500))
    finish(out,rows,[])


if __name__=="__main__":main(*map(Path,sys.argv[1:]))
