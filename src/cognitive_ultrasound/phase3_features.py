"""Replay frozen score once. Never feed counterfactual FM states back to the policy."""
import sys
from pathlib import Path
import numpy as np
import torch
from .phase3_readout import sources,case,digest,commit_array,fetch,clock
from .fusion_eval import policies,chosen,SCORE,SHA,locked
from .hset_train import generator,from_cold,process_noise,packed
from .predict_core import tick

COUNT=16
N=33


def residual_zero(z,mask):
    return z.mean(1).repeat_interleave(2,dim=1).masked_fill(~mask[:,None],0)


@torch.no_grad()
def run(out,data):
    s=sources(out,data)
    if chosen(out.parent/SCORE)["weights"]!=SHA:
        raise ValueError("score head identity")
    _,base,_,_=locked(out,data)
    model,p,heads=policies(out,base,s[1])
    head=heads["score"]
    for i,name in enumerate(s[1]["names"][:COUNT]):
        x,c,m,y,ref,tag=case(s,data,i)
        dest=out/"charts"/f"{i}.npz"
        key=digest([tag,SHA,N,"same-noise",(out/"revision.txt").read_text().strip()])
        if fetch(dest,key) is not None:
            continue
        device=p.device
        rng=generator(device,name,"online")
        start=tick(device)
        init=[torch.as_tensor(v[None],device=device) for v in
              (c["resume_posterior_samples"][...,-1],c["mask"],c["measurement"][...,0])]
        z=from_cold(model,init,rng)
        paths=[]
        for t in range(1,N):
            act,_=head.plan(model,z)
            np.testing.assert_array_equal(act[0].cpu().numpy(),m[t])
            obs=torch.as_tensor(y[t:t+1,...,0],device=device)
            noise=process_noise(model,packed(model,z),rng)
            neutral=head.assimilate(model,z,residual_zero(z,act),act,noise,p)
            real=head.assimilate(model,z,obs,act,noise,p)
            paths.append(torch.stack([v[0].mean(0) for v in (z,neutral,real)]))
            z=real
        low=torch.stack(paths).cpu().numpy()
        if low.shape!=(N-1,3,56,112) or not np.isfinite(low).all():
            raise ValueError("chart")
        commit_array(dest,dict(low=low),source=key,feature_s=tick(device)-start)
        print("CHART",i+1,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
