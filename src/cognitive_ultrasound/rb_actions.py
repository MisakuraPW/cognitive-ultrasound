"""Pre-measurement candidate construction and offline same-state BFmem branch labels."""
from pathlib import Path
from time import perf_counter
import sys
import torch
import numpy as np
from .rb_choose import (periodic,setup,bind,start,depth_grid,input_step,sequence,process_noise,
                         packed,reveal,atomic_json,digest,read_json,sha256)
from .rb_memory import training,checked,TAIL
from .rb_testbank import PREFIX
from .student_protocol import commit_array

SETS=("score","balanced","aged","jump","reverse","cycle")
CHANNELS=12


def proposals(net,head,z,age,past,t,phases=None,*,capture=False):
    """No observation of t. Candidate 0 is always the original frozen score."""
    score=net.scores(packed(net,z))
    if capture:
        from .fusion_engine import capture_select
        ref=capture_select(*head.selector(z,score))
    else:
        ref=head.plan(net,z)[0]
    s=score.clamp_min(1e-9)
    log=s.log()
    log=(log-log.mean(1,keepdim=True)).clamp(-5,5)
    def blocks(b):
        return torch.zeros_like(b,dtype=torch.bool).scatter(1,
            b.reshape(len(b),14,8).argmax(2)+8*torch.arange(14,device=b.device),True)
    old=age.clamp_max(16)/16
    plans=[ref,blocks(log),blocks(log+2*old)]
    plans.extend((periodic(k,t,z.device) if phases is None else phases[k]).expand_as(ref) for k in SETS[3:])
    masks=torch.stack(plans,1)
    theta=torch.linspace(-1,1,112,device=z.device)[None].expand_as(age)
    prev=[past[-j].float() if len(past)>=j else torch.zeros_like(age) for j in (1,2,3)]
    u=z.mean(1)
    sd=z.std(1,unbiased=False)
    f=torch.stack([theta,old,*prev,log,u.mean(1),u.std(1,unbiased=False),sd.mean(1),
                   sd[:,:18].mean(1),sd[:,18:37].mean(1),sd[:,37:].mean(1)],1)
    return f,masks


def branch(nets,z,prev,hist,state,m,frame,noise,depth):
    """Fan out before assimilation; per-branch posteriors and reader states remain separate."""
    net,head,reader=nets
    b=len(m)
    def expand(x):return x.expand(b,*x.shape[1:])
    hist=[tuple(expand(v) for v in w) for w in hist]
    obs=reveal(expand(frame),m)
    post=head.assimilate(net,expand(z),obs,m,expand(noise),None)
    one,_,_=input_step(hist,expand(prev),post,obs,m,expand(depth))
    out,_=sequence(reader,one,expand(state))
    return out[:,0]


@torch.no_grad()
def labels(nets,a,name,device,i):
    net,head,reader=nets
    z,m,y,rng=start(a,name,device)
    x=torch.as_tensor(a["label"],device=device)
    grid=depth_grid(device)
    age=torch.full_like(m,32.,dtype=torch.float)
    past=[]
    history,prev,h=[],None,None
    points=set(np.linspace(1,len(x)-1,min(len(x)-1,16),dtype=int))
    results=[]
    for t in range(len(x)):
        if t:
            noise=process_noise(net,packed(net,z),rng)
            if t in points:
                f,plans=proposals(net,head,z,age,past,t)
                p=branch(nets,z,prev,history,h,plans[0],x[t:t+1],noise,grid)
                mse=(p-x[t:t+1]).square().mean((1,2)).clamp_min(1e-12)
                gain=10*torch.log10(mse[:1]/mse)
                results.append((f[0],plans[0],gain))
            if i%4==3:
                m=periodic("jump",t,device)
                y=reveal(x[t:t+1],m)
                z=head.assimilate(net,z,y,m,noise,None)
            else:
                # The other 3/4 prefixes already exist with exactly this process RNG sequence.
                m=torch.as_tensor(a["mask"][t:t+1],device=device)
                y=reveal(x[t:t+1],m)
                z=torch.as_tensor(a["z"][t:t+1],device=device)
        one,history,prev=input_step(history,prev,z,y,m,grid)
        _,h=sequence(reader,one,h)
        age=torch.where(m,0.,(age+1).clamp_max(32))
        past=(past+[m])[-3:]
    f,plans,gain=[torch.stack(q).cpu().numpy() for q in zip(*results)]
    if not (np.isfinite(f).all() and np.isfinite(gain).all() and (plans.sum(-1)==14).all()):
        raise ValueError("training branches")
    return dict(features=f,masks=plans,gain=gain,t=np.array(sorted(points)))


def main(out,data):
    time=perf_counter()
    device,cohort,nets,lock=setup(out,data,"labels")
    tail=out.parent/f"{PREFIX}tail-{TAIL}"
    source,records,receipt=checked(tail)
    if source["seal"]!=cohort.meta["seal"] or source["cap"]!=64 or len(records)!=1024:raise ValueError("train")
    names=read_json(cohort.prior[0]/"model_run.json")["groups"]["train"]
    if digest(names)!=source["cohort"]:raise ValueError("names")
    lock.update(sets=SETS,channels=CHANNELS,train=receipt,labels="same state target dB vs score",
                prefix="i%4==3 jump else score",frames=16)
    bind(out,lock)
    sig=digest(lock)
    idx={}
    for part,n in (("train",1024),("dev",32)):
        train=training(cohort.prior,tail,source,records) if part=="train" else None
        idx[part]=[]
        for i in range(n):
            p=out/part/f"{i:04}.npz"
            key=digest([sig,part,i])
            if not p.with_suffix(".json").exists():
                a=train[i] if train is not None else cohort.case(i,"dev")
                name=names[i] if train is not None else cohort.names["dev"][i]
                commit_array(p,labels(nets,a,name,device,i),source=key)
            row=read_json(p.with_suffix(".json"))
            if row["source"]!=key or sha256(p)!=row["sha256"]:raise ValueError("label identity")
            idx[part].append(row)
            if i<2 or (i+1)%32==0:print("LABEL",part,i+1,round(perf_counter()-time,1),flush=True)
    atomic_json(out/"index.json",idx)
    atomic_json(out/"complete.json",dict(lock=sig,index=digest(idx)))
    print("BRANCH_OK",len(idx["train"]),len(idx["dev"]),flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
