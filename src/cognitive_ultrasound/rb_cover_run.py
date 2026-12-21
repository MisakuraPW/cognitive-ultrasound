"""Frozen ColdFlow from t=0. Per-video matched phase, risk and coverage study."""
import csv
from pathlib import Path
import sys
from time import perf_counter
import torch
import numpy as np
from .rb_cover import RULES,Sweep,validate
from .rb_choose import (setup,bind,depth_grid,process_noise,packed,reveal,sequence,generator,
    input_step,timing,table,raw,read_json,atomic_json,digest,sha256,report_bundle,TestBank,
    evaluate,tick,READER,load)
from .rb_testbank import PREFIX,fingerprint,frames_for
from .rb_online_check import archive
from .rb_online import ColdFlow,WEIGHTS
from .rb_feedback import Feedback


def assets(out,d):
    root=out.parent
    flow=ColdFlow().to(d)
    correction=Feedback("plain").to(d)
    sources={}
    for task,module in (("cold-flow-2027840",flow),("feedback-plain-2029460",correction)):
        p=root/(PREFIX+task)
        arch=archive(p)
        s=read_json(p/"selected.json")
        cfg=read_json(p/"model_run.json")
        if (s["signature"]!=digest(cfg) or s["sha"]!=sha256(p/s["file"]) or cfg["reader"]!=READER
            or (module is flow and s["sha"]!=WEIGHTS["flow.pt"])
            or (module is correction and (cfg["mode"]!="plain" or s["sha"]!=
                "9ec6cfbd08681897c9ea65d56ce2c95bff3806e1efb5b050c84819ca8a7962d8"))):
            raise ValueError("frozen model")
        sources[task]=[arch,s["sha"]]
        module.load_state_dict(load(p/s["file"]))
        module.eval().requires_grad_(False)
        if module is flow:
            old={}
            for part in ("val","test"):
                with (p/(part+".csv")).open(encoding="utf-8-sig") as f:
                    old[part]=[r for r in csv.DictReader(f) if r["method"]=="flow" and r["mode"]=="grid"]
    p=root/(PREFIX+"risk-2032314")
    sources["risk"]=[archive(p),sha256(p/"predictors.json")]
    if sources["risk"][1]!="3f7b06fa613f6e2eddb935b7e4824f47a9890503c26ceccc21be1d5fa3441d2f":raise ValueError("risk fit")
    return flow,correction,read_json(p/"predictors.json")["next"],sources,old


@torch.no_grad()
def rollout(nets,flow,correction,coef,name,x,rule):
    net,head,reader=nets
    d=x.device
    rng=generator(d,name,"online")
    torch.randn(1,2,56,112,device=d,generator=rng)
    cold=generator(d,name,"blind-start")
    grid=depth_grid(d)
    sweep=None if rule=="score" else Sweep(rule,coef,d)
    prev,h,w,last=None,None,[],None
    imgs,late,masks,times,extra=[],[],[],[],[]
    begin=tick(d)
    for t in range(len(x)):
        t0=tick(d)
        if sweep is not None:m=sweep.action(t)
        elif t:m=head.plan(net,z)[0]
        else:m=(torch.arange(112,device=d)%8==0)[None]
        host=m.cpu()
        ready=tick(d)
        y=reveal(x[t:t+1],m)
        if t:z=head.assimilate(net,z,y,m,process_noise(net,packed(net,z),rng),None)
        else:z=flow.draw(y,m,cold,"flow")
        if sweep is not None:sweep.observe(y,m,z)
        updated=tick(d)
        one,w,prev=input_step(w,prev,z,y,m,grid)
        im,h=sequence(reader,one,h)
        img=im[:,0]
        end=tick(d)
        if t>=2:
            img0,h0,y0,m0,z0=last
            late.append(correction(img0,h0,h,y0,m0,y,m,z0,z)[0])
            extra.append(tick(d)-end)
        last=(img,h,y,m,z)
        masks.append(host[0])
        imgs.append(img[0])
        times.append([ready-t0,updated-ready,end-updated,end-t0])
    wall=tick(d)-begin
    m=torch.stack(masks).numpy()
    cost=timing(np.asarray(times),times[0][1],wall)
    cost["dual_wall_s"]=cost.pop("serial_wall_s")
    cost.update(cold_total_ms=times[0][3]*1000,correction_ms=np.mean(extra)*1000)
    return (torch.stack(imgs).cpu().numpy(),torch.stack([imgs[0],*late,imgs[-1]]).cpu().numpy(),
            m,dict(**cost,**validate(m,rule)))


def score(x,group,i,old):
    base,late0,ref,_=group["jump"]
    common=~np.logical_or.reduce([a[2] for a in group.values()])
    rows=[]
    for arm in RULES:
        y,u,m,cost=group[arm]
        n=1 if arm=="score" else 8
        np.testing.assert_array_equal(m[:n],ref[:n])
        np.testing.assert_array_equal(y[:n],base[:n])
        np.testing.assert_array_equal(u[[0,-1]],y[[0,-1]])
        row=dict(case=i,rule=arm,mask=raw(m),**evaluate(x,y,m,y[0]),**cost)
        if arm=="score":
            if int(old["case"])!=i or old["mask"]!=raw(m[0]) or int(old["frames"])!=len(x):
                raise ValueError("flow-grid identity")
            for field in ("all_psnr","all_ssim","all_unobserved_mae","warm_psnr"):
                if abs(row[field]-float(old[field]))>1e-5:raise ValueError("flow-grid "+field)
        row.update({"late_"+k:v for k,v in evaluate(x,u,m,y[0]).items() if k.endswith(("psnr","ssim","mae","mse"))})
        for tag,image,target,stop in (("now",y,base,len(x)),("late",u,late0,len(x)-1)):
            sl=slice(1,stop)
            err=np.abs(image-x).mean(1)[sl]
            other=np.abs(target-x).mean(1)[sl]
            free=~(m|ref)[sl]
            row[tag+"_joint_mae"]=err[common[sl]].mean()
            row[tag+"_free_mae"]=err[free].mean()
            row[tag+"_jump_free_mae"]=other[free].mean()
        rows.append(row)
    return rows


def compare(rows,part):
    result=[]
    by={k:[r for r in rows if r["rule"]==k] for k in RULES}
    n=len(by["jump"])
    rng=np.random.default_rng(20261126)
    ix=rng.integers(0,n,(4000,n))
    for a,b in [*((k,"jump") for k in RULES if k!="jump"),("spread","update"),
                ("mixed","particles"),("particles","last"),("spread","particles")]:
        for k in ("all_psnr","all_ssim","all_unobserved_mae","all_temporal_mae","tail_psnr",
                  "late_all_psnr","late_all_ssim","late_lag1_psnr","late_lag1_unobserved_mae",
                  "late_all_temporal_mae","now_joint_mae","late_joint_mae","blind3","age_max"):
            v,w=[np.array([r[k] for r in by[g]]) for g in (a,b)]
            diff=v-w
            l,h=np.quantile(diff[ix].mean(1),[.025,.975])
            result.append(dict(split=part,rule=a,baseline=b,metric=k,n=n,mean=v.mean(),ref=w.mean(),
                delta=diff.mean(),lo=l,hi=h,positive=int((diff>0).sum()),p05=np.quantile(diff,.05)))
    return result


def main(out,data):
    start=perf_counter()
    d,group,nets,lock=setup(out,data,"cover")
    bank=TestBank(out,data)
    flow,head,coef,sources,old=assets(out,d)
    lock.update(rules=RULES,source=sources,first="phase0 ColdFlow4",power=.55,kernel=4,ema=.5,
                block=16,past=8,clip=[.501,1.499],test_index=bank.run["index"],
                timing="single video, GPU resident, decision D2H, serial excludes lag, dual wall includes lag")
    bind(out,lock)
    summary,paired=[],[]
    for part,n,total in (("val",400,67996),("test",500,88167)):
        rows=[]
        for i in range(n):
            name=bank.names[i] if part=="test" else group.names["eval"][i]
            src=bank.c["files"][name]["file"] if part=="test" else group.meta["files"][name]
            sig=digest([lock,part,i,name,src])
            dest=out/part/f"{i:03}.json"
            if not dest.exists():
                if fingerprint(data/part/name)!=src:raise ValueError("image")
                x=frames_for(data,part,name)[...,0]
                device_x=torch.as_tensor(x,device=d)
                order=RULES[i%len(RULES):]+RULES[:i%len(RULES)]
                g={r:rollout(nets,flow,head,coef,name,device_x,r) for r in order}
                atomic_json(dest,dict(signature=sig,rows=score(x,g,i,old[part][i]),
                    bits={r:np.packbits(v[2],axis=1).tobytes().hex() for r,v in g.items()}))
                del g,device_x
            receipt=read_json(dest)
            if receipt["signature"]!=sig or [r["rule"] for r in receipt["rows"]]!=list(RULES):
                raise ValueError("wrong source")
            for r in receipt["rows"]:
                m=np.unpackbits(np.frombuffer(bytes.fromhex(receipt["bits"][r["rule"]]),np.uint8))
                m=m.reshape(r["frames"],112).astype(bool)
                if raw(m)!=r["mask"] or r["case"]!=i:raise ValueError("action")
                validate(m,r["rule"])
            rows.extend(receipt["rows"])
            if i<2 or (i+1)%10==0:print("COVER",part,i+1,round(perf_counter()-start,1),flush=True)
        for rule in RULES:
            v=[r for r in rows if r["rule"]==rule]
            if len(v)!=n or sum(r["frames"] for r in v)!=total:raise ValueError("frames")
            summary.append(dict(split=part,rule=rule,n=n,worst=max(r["age_max"] for r in v),
                **{k:np.mean([r[k] for r in v]) for k in ("all_psnr","late_all_psnr","all_ssim",
                   "all_unobserved_mae","all_temporal_mae","tail_psnr","late_lag1_psnr","now_joint_mae",
                   "late_joint_mae","age_mean","age_max","blind3","sliding16_missing","serial_ms","correction_ms")}))
        table(out/(part+".csv"),rows)
        paired.extend(compare(rows,part))
    table(out/"summary.csv",summary)
    table(out/"paired.csv",paired)
    atomic_json(out/"run.json",dict(wall=perf_counter()-start))
    report_bundle(out,["model_run.json","run.json","device.json","summary.csv","paired.csv","val.csv","test.csv"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("COVER_OK",len(summary),flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
