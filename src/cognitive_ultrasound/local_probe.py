"""One posterior corrector, one selection, read-only 2009273 reference."""
from pathlib import Path
import csv,sys
import numpy as np
from .selector_pair import inputs,metric
from .fusion_eval import (reference_result,artifact,fetch,commit_array,read,
    sha256,digest,read_json,atomic_json,chosen,bind,table,report_bundle,SHA)
from .predict_report import interval

ARMS=("base","mean","joint","readout")
PARENT="flow-student-belief-adapt-f0-2009273"
MANIFEST="908d99b02459ee20d49d23615cdb80b2087af3d2b36515189541afe8e1dcdcae"
CASES="fa357c5d06752170e3fbc835df8cac7909314e9f6f4a6898db7be0624f074165"


def context(out,data):
    root,base,c,v,shared,info,old,_=inputs(out,data,"f0")
    parent=out.parent/PARENT
    if sha256(parent/"model_run.json")!=MANIFEST or sha256(parent/"cases.csv")!=CASES:
        raise ValueError("prior reference identity")
    rec=read_json(parent/"model_run.json")
    if rec["reference"]!=digest(info) or rec["evaluation"]!=digest(info["names"][:64]) or rec["score"]!=SHA:
        raise ValueError("evaluation mismatch")
    lock=dict(revision=(out/"revision.txt").read_text().strip(),parent=MANIFEST,baseline=CASES,
        train=digest(c["groups"]["train"][:256]),cal=digest(c["groups"]["train"][:32]),
        dev=digest(v["cases"][:32]),evaluation=rec["evaluation"],backbone=rec["models"]["f0"],
        selector=SHA,arms=list(ARMS),train_frames=24,dev_frames=32,epochs=5,batch=8,
        criterion="joint autonomous unmeasured (MAE+empirical CRPS)/2",seed=4071,
        backend=rec["backend"],particles=4,nfe=2,lines=14)
    bind(out,lock)
    return root,base,c,v,shared,info,old,parent,lock


def reference(parent,shared,n,src):
    old=fetch(artifact(parent,"fm",n),digest([src,chosen(parent)]))
    ref=reference_result(shared,n,src,"score")
    if old is None or not np.array_equal(old["mask_transfer"],ref["masks"]):
        raise ValueError("prior score trajectory mismatch")
    return ref


def train_actions(out,data):
    import torch
    from .local_correct import (Correct,train,unroll,Strategy,load,generator,depth_chart,measure,packed)
    from .predict_run import configure,environment,StudentFlow
    root,base,c,v,shared,info,old,parent,lock=context(out,data)
    device=configure(False,3)
    if sha256(base/"selected.pt")!=lock["backbone"]:raise ValueError("F0 drift")
    net=StudentFlow("a-large",stable=True)
    net.load_state_dict(load(base/"selected.pt")["model"],strict=True)
    head=Strategy("score")
    head.load_state_dict(load(old/"selected.pt"),strict=True)
    net.to(device).eval().requires_grad_(False)
    head.to(device).eval().requires_grad_(False)
    torch.manual_seed(4071)
    mod=Correct().to(device)
    atomic_json(out/"torch.json",environment(device))
    if not (out/"selected.json").exists():
        train(out,root,c,v,data,lock,net,head,mod,device)
    sel=chosen(out)
    mod.load_state_dict(load(out/"selected.pt"))
    mod.eval()
    with torch.no_grad():
        for i,n in enumerate(info["names"][:64]):
            x,a,src=read(shared,data,n,info)
            key=digest([src,sel])
            file=artifact(out,"fm",n)
            if fetch(file,key) is not None:continue
            ref=reference(parent,shared,n,src)
            xx=torch.as_tensor(x[...,0],device=device)
            init=[torch.as_tensor(q[None],device=device) for q in
                (a["resume_posterior_samples"][...,-1],a["mask"],a["measurement"][...,0])]
            items=[xx[None],*init,torch.tensor([len(xx)],device=device)]
            target=depth_chart(xx[1:])
            result={}
            for tag in ARMS:
                scale=sel["scales"].get(tag)
                timing=[]
                def run(force=None):
                    return unroll(net,head,mod,items,tag,generator(device,n,"online"),
                                  scale=scale,forced=force,times=timing if force is None else None)
                z,mask,raw=run()
                m=mask[0]
                if tag=="base":
                    np.testing.assert_array_equal(m.cpu().numpy(),ref["masks"])
                    common=mask
                    forced=z
                else:
                    forced=run(common)[0]
                    torch.testing.assert_close(m[:2],common[0,:2],rtol=0,atol=0)
                if not (m.sum(1)==14).all():raise ValueError("line count")
                # Only prior-frame readouts that actually generated an action.
                logs=net.scores(packed(net,z[0,:-1])).clamp_min(1e-9).log()
                result["log_"+tag]=np.array([float(logs.mean()),float(logs.std(unbiased=False))])
                result["mask_"+tag]=m.cpu().numpy()
                result["ms_"+tag]=np.asarray(timing)
                result["own_"+tag]=measure(z[0],target,~m[1:]).cpu().numpy()
                result["forced_"+tag]=measure(forced[0],target,~common[0,1:]).cpu().numpy()
                result["shift_"+tag]=np.array([float((raw.mean(2)-z.mean(2)).abs().mean()),
                    float(raw.std(2,unbiased=False).mean()),float(z.std(2,unbiased=False).mean())])
            if not all(np.isfinite(t).all() for t in result.values()):raise FloatingPointError("state")
            commit_array(file,result,source=key)
            print("LOCAL_ACTION",i+1,flush=True)


def back(out,data,checkpoint):
    from .recon_single import SingleReplay
    _,_,_,_,shared,info,_,parent,_=context(out,data)
    if {f.relative_to(checkpoint).as_posix():sha256(f) for f in checkpoint.rglob("*") if f.is_file()}!=info["official"]:
        raise ValueError("backend identity")
    with (parent/"cases.csv").open(encoding="utf-8-sig") as f:
        baseline={int(r["case"]):r for r in csv.DictReader(f) if r["arm"]=="transfer"}
    if sorted(baseline)!=list(range(64)):raise ValueError("baseline")
    engine=SingleReplay(checkpoint,16)
    rows=[]
    sel=chosen(out)
    for i,n in enumerate(info["names"][:64]):
        x,a,src=read(shared,data,n,info)
        ref=reference(parent,shared,n,src)
        file=artifact(out,"fm",n)
        fm=fetch(file,digest([src,sel]))
        np.testing.assert_array_equal(fm["mask_base"],ref["masks"])
        output=artifact(out,"scored",n).with_suffix(".json")
        key=digest([src,sel,sha256(file)])
        if not output.exists():
            current=[]
            for tag in ARMS:
                m=fm["mask_"+tag]
                qa=("psnr","ssim","unobserved_mae","mae","psnr_late")
                if tag=="base":
                    quality={k:float(baseline[i][k]) for k in qa}
                    if int(baseline[i]["warm"])!=len(x)-1:raise ValueError("warm count")
                else:
                    obs=np.where(m[:,None,:,None],x,np.float32(0))
                    r=engine.run(a,m,obs)
                    np.testing.assert_array_equal(r["keys"],ref["keys"])
                    q=[metric(u,y,t) for u,y,t in zip(x[1:],r["images"][1:],m[1:],strict=True)]
                    quality={k:np.mean([v[k] for v in q]) for k in qa[:-1]}
                    quality["psnr_late"]=np.mean([v["psnr"] for v in q[-16:]])
                vals=dict(case=i,arm=tag,warm=len(x)-1,**quality,
                    action_ms=fm["ms_"+tag][1:].mean(),p95_ms=np.quantile(fm["ms_"+tag][1:],.95),
                    overlap=(m[1:]&ref["masks"][1:]).sum(1).mean())
                vals["log_mean"],vals["log_sd"]=fm["log_"+tag]
                vals["shift"],vals["raw_sd"],vals["output_sd"]=fm["shift_"+tag]
                for pref in ("own","forced"):
                    for j,k in enumerate(("mae","crps","sd")):
                        t=fm[pref+"_"+tag][:,j]
                        vals[pref+"_"+k]=t.mean()
                        vals[pref+"_late_"+k]=t[-16:].mean()
                if not all(np.isfinite(v) for k,v in vals.items() if k!="arm"):raise FloatingPointError(tag)
                current.append(vals)
            atomic_json(output,dict(key=key,rows=current))
        item=read_json(output)
        if item["key"]!=key:raise ValueError("resume")
        rows.extend(item["rows"])
        print("LOCAL_BACK",i+1,flush=True)
    if len(rows)!=256 or sum(v["warm"] for v in rows)!=4*4024:raise ValueError("incomplete")
    table(out/"cases.csv",rows)
    summary={}
    for label in ARMS[1:]:
        summary[label]={k:interval([v[k]-b[k] for v,b in zip(
            [z for z in rows if z["arm"]==label],rows[::4],strict=True)])
            for k in ("psnr","psnr_late","ssim","unobserved_mae","forced_crps","own_crps")}
    atomic_json(out/"summary.json",summary)
    report_bundle(out,["model_run.json","curve.csv","selected.json","cases.csv","summary.json","revision.txt","torch.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("LOCAL_OK",len(rows),flush=True)


if __name__=="__main__":
    out,data,checkpoint=map(Path,sys.argv[1:4])
    if sys.argv[4]=="fm":train_actions(out,data)
    elif sys.argv[4]=="back":back(out,data,checkpoint)
    else:raise ValueError("phase")
