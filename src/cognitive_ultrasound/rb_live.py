"""Serial F0+score and locked BFmem. No write back into the acquiring model."""
import sys,csv
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import torch

from .rb_cohort import (Cohort,lock_run,finish,SEAL,READER,MEMORY,PREFIX,read_json,
    sha256,digest,atomic_json,WEIGHT,SHA,table)
from .rb_train import Reader,data_for,infer,load,configure,environment
from .rb_model import sequence
from .rb_metrics import sections
from .hset_train import generator,tick,process_noise,packed,from_cold,reveal,Strategy,StudentFlow
from .recon_bank import commit_array,fetch
from .fusion_eval import SCORE


def input_step(w,prev,z,y,m,depth):
    # w: up to two past sparse frames. Assumes [1,4,56,112] physical chart.
    low=(y[:,0::2]+y[:,1::2])*.5
    high=(y[:,0::2]-y[:,1::2])*.5
    obs=(low,high,m[:,None].expand_as(low),torch.ones_like(low))
    w=(w+[obs])[-3:]
    padded=[(torch.zeros_like(low),)*4]*(3-len(w))+w
    features=torch.stack([frame[j] for j in range(4) for frame in padded]+[depth],1)
    mu=(z[:,0]+z[:,1]+z[:,2]+z[:,3])*.25
    dm=torch.zeros_like(mu) if prev is None else mu-prev
    innov=torch.zeros_like(mu) if prev is None else (low-prev)*m[:,None]
    a=dict(w=features,mu=mu,dm=dm,innov=innov,z=z,obs=y,mask=m)
    return {k:v[:,None] for k,v in a.items()},w,mu


@torch.no_grad()
def stream(net,head,reader,truth,initial,name,delay=None):
    device=truth.device
    depth=torch.as_tensor(np.linspace(-1,1,56,dtype="f"),device=device)[None,:,None].expand(1,56,112)
    rng=generator(device,name,"online")
    images,particles,masks,times=[],[],[],[]
    history,prev,state=[],None,None
    begin=tick(device)
    z=from_cold(net,initial,rng)
    m,y=initial[1:]
    init=tick(device)-begin
    for t in range(len(truth)):
        start=tick(device)
        if t:
            m=head.plan(net,z)[0]
            host_mask=m.cpu()
            action=tick(device)
            y=reveal(truth[t:t+1],m)
            z=head.assimilate(net,z,y,m,process_noise(net,packed(net,z),rng),None)
        else:
            host_mask=m.cpu()
            action=tick(device)
        assimilated=tick(device)
        one,history,prev=input_step(history,prev,z,y,m,depth)
        img,state=sequence(reader,one,state)
        if delay is not None:delay(one,img,state)
        end=tick(device)
        times.append((action-start,assimilated-action,end-assimilated,end-start))
        images.append(img[0,0])
        particles.append(z[0])
        masks.append(host_mask[0])
    wall=tick(device)-begin
    return (torch.stack(images).cpu().numpy(),torch.stack(masks).numpy(),
            torch.stack(particles).cpu().numpy(),np.array(times),init,wall)


def timing(t,init,wall):
    q=dict(init_s=init,first_readout_s=t[0,2],first_warm_ms=t[1,3]*1000,serial_wall_s=wall)
    for k,name in enumerate(("decision","assimilation","readout","serial")):
        v=1000*t[2:,k]
        q.update({name+"_ms":v.mean(),name+"_p95":np.quantile(v,.95),name+"_s":t[1:,k].sum()})
    return q


def main(out,data):
    start=clock()
    group=Cohort(out,data)
    prev=out.parent/f"{PREFIX}mem-bfmem-811-{MEMORY}"
    old=read_json(prev/"model_run.json")
    sel=read_json(prev/"selected.json")
    files=read_json(prev/"complete.json")["members"]
    weights=prev/sel["file"]
    if (any(sha256(prev/f)!=files[f] for f in ["selected.json","cases.csv","model_run.json"]) or
        sel["signature"]!=digest(old) or old["trajectories"]!=SEAL or
        sel["sha"]!=READER or sha256(weights)!=READER or sha256(group.base/"selected.pt")!=WEIGHT or
        sha256(out.parent/SCORE/"selected.pt")!=SHA):
        raise ValueError("readout lineage")
    with (prev/"cases.csv").open(encoding="utf-8-sig") as f:
        baseline={int(r["case"]):r for r in csv.DictReader(f) if r["segment"]=="full"}
    sig=lock_run(out,reader=READER,source=MEMORY,seed="online",cold="reused",
        timing="resident frames; plan to host mask, reveal and assimilate, causal readout to GPU; synchronized")
    device=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    atomic_json(out/"device.json",environment(device))
    net=StudentFlow("a-large",stable=True)
    head=Strategy("score")
    reader=Reader("bfmem")
    for model,state in [(net,load(group.base/"selected.pt")["model"]),
                        (head,load(out.parent/SCORE/"selected.pt")),(reader,load(weights))]:
        model.load_state_dict(state)
        model.to(device).eval().requires_grad_(False)
    rows,stats=[],[]
    for i,n in enumerate(group.names["eval"]):
        path=out/"cases"/f"{i:03}.json"
        target=out/"bf"/f"{i:03}.npz"
        identity=digest([sig,i,group.idx["eval"][i]])
        if not path.exists():
            a=group.case(i)
            cold,key=group.cold(i,a)
            init=[torch.as_tensor(v[None],device=device) for v in (
                cold["resume_posterior_samples"][...,-1],cold["mask"],cold["measurement"][...,0])]
            y,m,z,t,prep,wall=stream(net,head,reader,torch.as_tensor(a["label"],device=device),init,n)
            np.testing.assert_array_equal(m,a["mask"])
            np.testing.assert_array_equal(z,a["z"])
            np.testing.assert_array_equal(y*m[:,None],a["y"])
            ref,_=infer(reader,data_for(a),device,i,timing=True)
            diff=float(np.max(abs(y-ref[:,0])))
            np.testing.assert_allclose(y,ref[:,0],rtol=2e-4,atol=2e-4)
            values=[dict(case=i,frames=len(y),arm="bfmem",**r)
                    for r in sections(a["label"],y,m,z,t[:,2])]
            delta=values[0]["psnr"]-float(baseline[i]["psnr"])
            if abs(delta)>.001:raise ValueError("stored BFmem quality mismatch")
            commit_array(target,dict(pred=y),source=identity)
            stat=dict(case=i,warm=len(y)-1,max_abs=diff,psnr_delta=delta,**timing(t,prep,wall))
            atomic_json(path,dict(identity=identity,sha=sha256(target),rows=values,timing=stat,cold=key))
        r=read_json(path)
        if r["identity"]!=identity or sha256(target)!=r["sha"]:raise ValueError("archive")
        rows.extend(r["rows"])
        stats.append(r["timing"])
        if i<2 or (i+1)%16==0:print("LIVE",i+1,stats[-1]["max_abs"],stats[-1]["serial_ms"],flush=True)
    table(out/"timing.csv",stats)
    finish(out,rows,["bfmem"],clock()-start,["timing.csv"])


if __name__=="__main__":main(*map(Path,sys.argv[1:]))
