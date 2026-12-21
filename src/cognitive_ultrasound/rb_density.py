"""Transport the phase-3 scan across a slowly varying angular measure.

Only update the density between blocks. No measured values enter a proposal
until after the full mask is available to the host. No change to F0 or readers.
"""
import csv
from pathlib import Path
import sys
from time import perf_counter
import torch
import numpy as np
from .rb_choose import (setup,bind,depth_grid,process_noise,packed,reveal,sequence,
    input_step,timing,table,raw,read_json,atomic_json,digest,sha256,report_bundle,TestBank,
    start,coverage,evaluate,tick,READER,load)
from .rb_testbank import PREFIX,history,fingerprint
from .rb_cross import LAG
from .rb_lag import Lag,Observer
from .preparation.common import read_frames

RULES=("jump","shared","last","mean","particles")


def rms(image):
    # [B,K,D,W] or [B,D,W]. One-sided differences at physical boundaries.
    g=torch.cat((image[...,1:2]-image[...,:1],
                 .5*(image[...,2:]-image[...,:-2]),image[...,-1:]-image[...,-2:-1]),-1)
    return g.square().flatten(1,-2).mean(1).sqrt()


def kernel(device):
    x=torch.arange(112,device=device,dtype=torch.float)
    k=torch.exp(-.5*((x[:,None]-x[None])/4)**2)
    return k/k.sum(1,keepdim=True)


def transform(r,k):
    v=r@k.T
    v=(v/v.mean(1,keepdim=True).clamp_min(1.e-8)).pow(.55).clamp(.5,1.5)
    return v/v.mean(1,keepdim=True)


def plan(density,t):
    # Even after normalization, each individual column has mass <=3 < 8.
    targets=8*torch.arange(14,device=density.device)+3*(t-1)%8+.5
    cols=torch.searchsorted(density.cumsum(-1),targets[None].expand(len(density),-1).contiguous())
    return torch.zeros_like(density,dtype=torch.bool).scatter(1,cols,True)


class Rhythm:
    def __init__(self,rule,static):
        if rule not in RULES:raise ValueError(rule)
        self.rule=rule
        self.k=kernel(static.device)
        self.static=static
        self.density=torch.ones_like(static)
        self.block=[]
        self.last=None
        self.maps=[]

    def action(self,t):
        if (t-1)%8==0:
            if t>1 and self.rule!="jump":
                if self.rule=="shared":new=self.static
                elif self.rule=="last":new=transform(rms(self.last),self.k)
                else:
                    if len(self.block)!=8:raise ValueError("incomplete block")
                    new=transform(torch.stack(self.block).mean(0),self.k)
                self.density=.5*self.density+.5*new
                self.block=[]
            self.maps.append(self.density)
        return plan(self.density,t)

    def observe(self,y,m,z):
        if self.rule=="last":
            low=(y[:,::2]+y[:,1::2])*.5
            self.last=torch.where(m[:,None],low,torch.zeros_like(low) if self.last is None else self.last)
        if self.rule=="mean":self.block.append(rms(z.mean(1)))
        if self.rule=="particles":self.block.append(rms(z))


def fit_static(data,c):
    # Average time within patient, then average patients. Never fit on evaluation.
    vals=[]
    for name in c["groups"]["train"]:
        if fingerprint(data/"train"/name)!=c["files"][name]["file"]:raise ValueError("train file")
        x=read_frames(dict(data_root=data),"train",name,min(64,c["files"][name]["count"]),0)[...,0]
        vals.append(rms(torch.as_tensor(.5*(x[:,::2]+x[:,1::2]))).mean(0))
    if len(vals)!=1024:raise ValueError("train")
    d=transform(torch.stack(vals).mean(0,keepdim=True),kernel("cpu"))
    if not torch.isfinite(d).all():raise ValueError("static prior")
    return d[0].tolist()


def geometry(m,d):
    x=m[1:]
    phase=3*np.arange(len(x))%8
    jump=np.arange(112)[None,:]%8==phase[:,None]
    if (not np.all(m.sum(1)==14) or not np.array_equal(x[:8],jump[:8])
        or not np.isfinite(d).all() or not np.allclose(d.sum(1),112,atol=1e-4)):
        raise ValueError("rhythm or mass")
    stats=coverage(m)
    blind=np.lib.stride_tricks.sliding_window_view(x,3,axis=0).any(-1)
    padded=np.pad(blind,((0,0),(1,1)))
    age=np.arange(len(x))[:,None]
    age=age-np.maximum.accumulate(np.where(x,age,-1),axis=0)
    indices=np.where(x)[1].reshape(-1,14)
    gap=np.diff(np.pad(indices,((0,0),(1,1)),constant_values=(-1,112)),axis=1)-1
    return dict(**stats,warm_blind3=(~(padded[:,2:]|blind|padded[:,:-2])).mean(),
        longest_unseen=int(age.max()),largest_gap=int(gap.max()),
        spacing_le4=float((np.diff(indices,axis=1)<=4).mean()),
        repeat8=float((x[8:]&x[:-8]).sum(1).mean()) if len(x)>8 else None,
        changed=float((x!=jump).sum(1).mean()/2),density_sd=float(d.std(1).mean()),
        block_change=float(np.abs(np.diff(d,axis=0)).mean()) if len(d)>1 else 0.)


@torch.no_grad()
def run(nets,lag,a,n,rule,static):
    net,head,reader=nets
    device=static.device
    truth=torch.as_tensor(a["label"],device=device)
    grid=depth_grid(device)
    z,m,y,rng=start(a,n,device)
    w,prev,state=[],None,None
    policy=Rhythm(rule,static)
    observer=Observer(lag)
    now,history,dt=[],[],[]
    begin=tick(device)
    for t in range(len(truth)):
        t0=tick(device)
        if t:m=policy.action(t)
        host=m.cpu()
        ready=tick(device)
        if t:
            y=reveal(truth[t:t+1],m)
            z=head.assimilate(net,z,y,m,process_noise(net,packed(net,z),rng),None)
            policy.observe(y,m,z)
        updated=tick(device)
        one,w,prev=input_step(w,prev,z,y,m,grid)
        img,state=sequence(reader,one,state)
        end=tick(device)
        observer(one,img,state)
        history.append(host[0])
        now.append(img[0,0])
        dt.append((ready-t0,updated-ready,end-updated,end-t0))
    wall=tick(device)-begin
    pred=torch.stack(now).cpu().numpy()
    late=observer.output()
    np.testing.assert_array_equal(late[[0,-1]],pred[[0,-1]])
    mask=torch.stack(history).numpy()
    if rule=="jump":np.testing.assert_array_equal(mask[1:],np.arange(112)[None]%8==(3*np.arange(len(mask)-1)[:,None])%8)
    s=timing(np.array(dt),0.,wall)
    s["dual_wall_s"]=s.pop("serial_wall_s")
    s.pop("init_s")
    s["correction_ms"]=float(1000*np.mean(observer.cost))
    return pred,late,mask,dict(**s,**geometry(mask,torch.cat(policy.maps).cpu().numpy()))


def compare(group,x,first,i,prior=None):
    fixed,late0,base,_=group["jump"]
    common=~np.logical_or.reduce([v[2] for v in group.values()])
    rows=[]
    for name,(pred,late,m,cost) in group.items():
        np.testing.assert_array_equal(m[:9],base[:9])
        np.testing.assert_array_equal(pred[:9],fixed[:9])
        np.testing.assert_array_equal(late[:8],late0[:8])
        row=dict(case=i,rule=name,mask=raw(m),**evaluate(x,pred,m,first),**cost)
        if name=="jump" and prior:
            old,=[r for r in prior["rows"] if r["rule"]=="jump"]
            if old["mask"]!=row["mask"] or abs(old["all_psnr"]-row["all_psnr"])>1e-5:
                raise ValueError("2027611 jump mismatch")
        row["checked_jump"]=int(bool(prior))
        other=evaluate(x,late,m,first)
        row.update({"late_"+k:v for k,v in other.items() if k.endswith(("psnr","ssim","mae","mse"))})
        for label,v,ref,stop in (("now",pred,fixed,len(x)),("late",late,late0,len(x)-1)):
            valid=slice(1,stop)
            free=(~(base|m))[valid]
            err=np.abs(v[valid]-x[valid]).mean(1)
            baseline=np.abs(ref[valid]-x[valid]).mean(1)
            row[label+"_joint_mae"]=float(err[common[valid]].mean())
            row[label+"_free_mae"]=float(err[free].mean())
            row[label+"_jump_free_mae"]=float(baseline[free].mean())
        rows.append(row)
    return rows


def main(out,data):
    begin=perf_counter()
    device,cohort,nets,lock=setup(out,data,"density")
    bank=TestBank(out,data)
    c=history(out,data)[3]
    path=out.parent/f"{PREFIX}test-lag1-2027094"
    sel=read_json(path/"selected.json")
    parent=read_json(path/"model_run.json")
    if (parent["reader"]!=READER or parent["lag"]!=1 or sel["signature"]!=digest(parent)
        or sha256(path/sel["file"])!=LAG or sel["sha"]!=LAG):raise ValueError("lag")
    lag=Lag(1).to(device)
    lag.load_state_dict(load(path/sel["file"]))
    lag.eval()
    lock.update(rules=list(RULES),lag=LAG,train=digest(c["groups"]["train"]),trajectory=bank.run["index"],
        angle_sigma=4,block=8,power=.55,ema=.5,fit="first up to 64 frames, 1024 train",
        timing="GPU preloaded, shared cold omitted, current serial excludes optional refinement, wall includes both")
    bind(out,lock)
    fit=out/"static.json"
    if not fit.exists():atomic_json(fit,dict(lock=digest(lock),weights=fit_static(data,c)))
    prior=read_json(fit)
    if prior["lock"]!=digest(lock):raise ValueError("fit")
    static=torch.tensor([prior["weights"]],device=device,dtype=torch.float32)
    old=out.parent/f"{PREFIX}choose-base-2027611"
    for part,count,frames in (("val",400,67996),("test",500,88167)):
        rows=[]
        for i in range(count):
            dest=out/part/f"{i:03}.json"
            key=bank.idx[i] if part=="test" else cohort.idx["eval"][i]
            sig=digest([prior,part,i,key])
            if not dest.exists():
                if part=="test":
                    a,cold=bank.case(i)
                    n=bank.names[i]
                else:
                    a=cohort.case(i)
                    cold,_=cohort.cold(i,a)
                    n=cohort.names["eval"][i]
                order=RULES[i%5:]+RULES[:i%5]
                g={r:run(nets,lag,a,n,r,static) for r in order}
                oldcase=old/part/f"{i:03}.json"
                result=compare(g,a["label"],cold["prediction"][...,0],i,
                               read_json(oldcase) if oldcase.is_file() else None)
                atomic_json(dest,dict(sig=sig,rows=result,
                    bits={name:np.packbits(values[2],axis=1).tobytes().hex() for name,values in g.items()}))
            info=read_json(dest)
            if info["sig"]!=sig:raise ValueError("resume")
            for r in info["rows"]:
                bits=np.frombuffer(bytes.fromhex(info["bits"][r["rule"]]),dtype=np.uint8)
                mask=np.unpackbits(bits).reshape(r["frames"],112).astype(bool)
                if raw(mask)!=r["mask"] or not np.all(mask.sum(1)==14):raise ValueError("mask")
            rows.extend(info["rows"])
            if i<2 or (i+1)%10==0:print("DENSITY",part,i+1,round(perf_counter()-begin,2),flush=True)
        for method in RULES:
            sub=[r for r in rows if r["rule"]==method]
            if [r["case"] for r in sub]!=list(range(count)) or sum(r["frames"] for r in sub)!=frames:
                raise ValueError("coverage")
        table(out/f"{part}.csv",rows)
    atomic_json(out/"run.json",dict(wall_s=perf_counter()-begin,source=bank.run["index"]))
    report_bundle(out,["model_run.json","device.json","run.json","static.json","test.csv","val.csv"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("DENSITY_OK",500,88167,flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
