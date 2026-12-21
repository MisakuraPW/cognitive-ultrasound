"""A single common training bank. No reference reconstructions or validation targets."""
from pathlib import Path
import sys
import numpy as np
import torch
from .rb_standard import (configure,cohort,frozen,WEIGHTS,Feedback,Legacy,Reader,attach,bind,environment,
    atomic_json,read_json,sha256,digest,video,fingerprint,tick)
from .rb_choose import input_step,sequence,depth_grid,packed,process_noise,reveal,generator
from .rb_actions import branch
from .hset import select
from .rb_innovation import Context,local,features,correlation
from .student_protocol import commit_array

SEED=811
K=7
POINTS=8


def components(root,d):
    models,hashes=frozen(root,"scoref",d)
    net=Reader("bfmem")
    head=Feedback("plain")
    hashes["reader"]=attach(root,2017792,net,WEIGHTS["reader.pt"])
    hashes["feedback"]=attach(root,2029460,head,"9ec6cfbd08681897c9ea65d56ce2c95bff3806e1efb5b050c84819ca8a7962d8")
    return models,Legacy(net,head).to(d).eval().requires_grad_(False),hashes


def swaps(m,order,position,b,w,random):
    # Three runners-up on exactly the same prefix, three random remaining unplanned lines.
    live=b+w[0,order[0,:position]].sum(0)
    first=live.masked_fill(m,-torch.inf).topk(3).indices
    skip=m.scatter(1,first,True)
    other=torch.rand((1,112),device=m.device,generator=random).masked_fill(skip,-1).topk(3).indices
    cols=torch.cat([order[:,position:position+1],first,other],1)[0]
    plans=m.expand(K,-1).clone()
    plans[:,cols[0]]=False
    plans.scatter_(1,cols[:,None],True)
    return plans,cols


@torch.no_grad()
def generate(x,name,i,models,reader):
    d=x.device
    flow,net,head=models
    c=Context(d)
    grid=depth_grid(d)
    rng=generator(d,name,"online")
    torch.randn(1,2,56,112,device=d,generator=rng)
    cold=generator(d,name,"blind-start")
    swap_rng=generator(d,name,"counterfactual-811")
    strata=np.array_split(np.arange(1,len(x)),min(POINTS,len(x)-1))
    draw=np.random.default_rng(SEED+i)
    points={int(draw.choice(stratum)):int(draw.integers(14)) for stratum in strata}
    s=None
    data=[]
    for t in range(len(x)):
        if not t:
            m=(torch.arange(112,device=d)%8==0)[None]
            y=reveal(x[t:t+1],m)
            z=flow.draw(y,m,cold,"flow")
        else:
            scores=net.scores(packed(net,z))
            b,w=head.selector(z,scores)
            b,_=local(b,c.age)
            m,order=select(b,w)
            eps=process_noise(net,packed(net,z),rng)
            if t in points:
                pos=points[t]
                plans,cols=swaps(m,order,pos,b,w,swap_rng)
                f=features(scores,s,c,"j")
                corr=correlation(z)[0][:,order[0]][:,:,cols]
                history=[tuple(v.unbind(0)) for v in s.past.unbind(0)]
                images=branch((net,head,reader.net),z,s.mu,history,s.h,plans,x[t:t+1],eps,grid)
                mse=(images-x[t:t+1]).square().mean((1,2)).clamp_min(1.e-12)
                gains=10*torch.log10(mse[:1]/mse)
                data.append((f[0],corr,order[0],cols,gains,plans))
            y=reveal(x[t:t+1],m)
            z=head.assimilate(net,z,y,m,eps,None)
        s=reader(y,m,z,s,False)[0]
        c.observe(y,m)
    fields={k:torch.stack(v).cpu().numpy() for k,v in zip(("x","r","order","cols","gain","plans"),zip(*data))}
    plans=fields.pop("plans")
    if (not all(np.isfinite(v).all() for v in fields.values()) or not (plans.sum(2)==14).all()
            or not ((plans[:,1:]!=plans[:,:1]).sum(2)==2).all() or not (fields["gain"][:,0]==0).all()):
        raise ValueError("swap branch contract")
    fields.update(t=np.array(list(points)),pos=np.array(list(points.values())))
    return fields


def main(out,data):
    d=configure(False,3)
    identity,groups=cohort()
    names=groups["train"]
    models,reader,hashes=components(out.parent,d)
    atomic_json(out/"device.json",environment(d))
    source=[fingerprint(data/"train"/n) for n in names]
    lock=dict(revision=(out/"revision.txt").read_text().strip(),identity=identity,train=digest(names),
        files=digest(source),weights=hashes,seed=SEED,prefix=64,points=POINTS,options=K,
        label="instant BFmem dB vs local, fixed prefix, one changed line, common noise",
        policy="ColdFlow4 F0 local0.5",precision="FP32")
    bind(out,lock)
    sig=digest(lock)
    index=[]
    start=tick(d)
    for i,n in enumerate(names):
        p=out/"train"/f"{i:04}.npz"
        key=digest([sig,i,n])
        if not p.with_suffix(".json").exists():
            values=generate(video(data,"train",n,d),n,i,models,reader)
            commit_array(p,values,source=key,count=len(values["pos"]))
        rec=read_json(p.with_suffix(".json"))
        if rec["source"]!=key or sha256(p)!=rec["sha256"]:raise ValueError("case receipt")
        index.append(rec)
        if i<2 or (i+1)%32==0:print("SWAPS",i+1,round(tick(d)-start,1),flush=True)
    atomic_json(out/"index.json",index)
    atomic_json(out/"complete.json",dict(run=sig,index=digest(index)))
    print("SWAPS_OK",len(names),sum(r["count"] for r in index),flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
