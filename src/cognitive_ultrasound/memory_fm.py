"""Compress only the angular information carried from t to t+1."""
import sys,time
from pathlib import Path
import numpy as np
import torch

from .memory_report import setup, FULL, ARMS, CHECK
from .cross_lock import jobs, artifact, commit_array, read, fetch
from .cross_fm import measure
from .evolve_metrics import matches
from .predict_run import frozen, WEIGHTS, environment, configure
from .predict_core import cold, chart, packed, process_noise, integrate, depth_chart, reveal, generator
from .sequence_belief import choose
from .preparation.common import atomic_json


def basis(device):
    j=torch.arange(112,dtype=torch.float64,device=device)
    d=torch.cos((torch.pi/112)*j[:,None]*(j[None]+.5))*(2/112)**.5
    d[0]/=2**.5
    return d.float()


def encode(z,keep,d):
    # 1 mean + 3 free deviations. Number 4 follows exactly by centering.
    if keep==FULL:
        return z
    c=z.mean(1,keepdim=True)
    r=z[:,:3]-c
    def reduce(a,k):
        return a if k==112 else a@d[:k].T
    return reduce(c,keep[0]),reduce(r,keep[1])


def decode(buf,d):
    if isinstance(buf,torch.Tensor):
        return buf
    def restore(a):
        k=a.shape[-1]
        return a if k==112 else a@d[:k]
    c,r=map(restore,buf)
    return c+torch.cat((r,-r.sum(1,keepdim=True)),1)


def label(p):
    return 'm%d_d%d'%p


@torch.no_grad()
def run_model(model,x,init,name,tag,seed,forced=None):
    # Batched independent branches. Warm RNG always draws just one chart per step.
    # The two runs start with the very same four children of the two CASL samples.
    pair,m,y=init
    cold_rng=generator(x.device,name,'online')
    z0=chart(model,cold(model,pair,m,y,4,cold_rng))
    key=cold_rng if seed=='online' else generator(x.device,name,seed)
    specs=[(mode,p) for mode in (('auto','fixed') if tag=='f0' else ('fixed',))
           for p in (ARMS if tag=='f0' else CHECK)]
    z=z0.expand(len(specs),-1,-1,-1).contiguous()
    d=basis(x.device)
    fixed=torch.tensor([mode=='fixed' for mode,p in specs],device=x.device)[:,None]
    history=[]
    for t in range(1,len(x)):
        score=model.scores(packed(model,z))
        proposal=choose(score)
        shared=proposal[:1] if forced is None else forced[t:t+1]
        mask=torch.where(fixed,shared,proposal)
        obs=reveal(x[t:t+1],mask)
        buffers=[encode(z[i:i+1],p,d) for i,(_,p) in enumerate(specs)]
        prev=torch.cat([decode(b,d) for b in buffers])
        eps=process_noise(model,packed(model,prev[:1]),key).expand(len(specs),-1,-1,-1)
        z=chart(model,integrate(model,packed(model,prev),obs,mask,eps))
        history.append((z,mask,proposal,score))
    states,masks,actions,scores=[torch.stack(u,1) for u in zip(*history)]
    if (not torch.isfinite(states).all() or not torch.isfinite(scores).all()
            or not (masks.sum(-1)==14).all() or not (actions.sum(-1)==14).all()):
        raise ValueError('invalid sequence')
    if not (actions[:,0]==actions[0,0]).all():
        raise ValueError('first proposal drift')
    target=depth_chart(x[1:])
    traces={}
    rows=[]
    for i,(mode,p) in enumerate(specs):
        j=specs.index((mode,FULL))
        u=~(masks[i]|masks[j])
        a=measure(states[i],target,u)
        b=measure(states[j],target,u)
        own=measure(states[i],target,~masks[i])
        err=a-b
        s=scores[i]
        ref=scores[j]
        dev=(s-ref).abs().mean()/ref.abs().mean().clamp_min(1e-12)
        act=actions[i].cpu().numpy()
        blk=states[i]
        v=dict(mae=a[:,0].mean(),crps=a[:,1].mean(),spread=a[:,2].mean(),
               own_mae=own[:,0].mean(),own_crps=own[:,1].mean(),
               d_mae=err[:,0].mean(),d_crps=err[:,1].mean(),
               late_mae=a[-16:,0].mean(),late_d_mae=err[-16:,0].mean(),
               late_d_crps=err[-16:,1].mean(),outside=(blk.abs()>1).float().mean(),
               peak=blk.abs().max(),score_delta=dev)
        row={k:float(t) for k,t in v.items()}
        row.update(matches(act,actions[j].cpu().numpy()))
        row.update(dof=p[0]+3*p[1],bytes_fp32=56*4*(p[0]+3*p[1]))
        rows.append(dict(arm=f'{tag}/{mode}/{label(p)}',seed=seed,**row))
        k=mode+'_'+label(p)
        traces[k]=torch.cat((m,masks[i]))
        traces[k+'_proposed']=actions[i]
        if mode=='fixed' and forced is not None and not torch.equal(traces[k],forced):
            raise ValueError('mismatched external masks')
    return rows,traces


@torch.no_grad()
def simulate(models,x,init,n):
    out={}
    stats=[]
    fixed=None
    for tag,model in models.items():
        for seed in ('online','alternate'):
            rows,masks=run_model(model,x,init,n,tag,seed,fixed)
            if fixed is None:
                fixed=masks['auto_'+label(FULL)]
                for p in CHECK:
                    out[label(p)]=masks['auto_'+label(p)].cpu().numpy()
                if not torch.equal(fixed,masks['fixed_'+label(FULL)]):
                    raise ValueError('forced identity')
            stats.extend(rows)
            for k,v in masks.items():
                out[tag+'_'+seed+'_'+k]=np.packbits(v.cpu().numpy(),axis=-1)
    if not np.isfinite([v for r in stats for k,v in r.items() if k not in ('arm','seed')]).all():
        raise ValueError('metric failure')
    return stats,out


def main(out,data,phase):
    base,info=setup(out,data)
    dev=configure(False,3)
    models=frozen(base,dev)
    atomic_json(out/('torch_'+phase+'.json'),dict(env=environment(dev),weights=WEIGHTS))
    for i,n in jobs(info,phase):
        path=artifact(out,'fm',n)
        x,a,src=read(out,data,n,info)
        if fetch(path,src) is not None:
            continue
        start=time.monotonic()
        init=[torch.as_tensor(v[None],device=dev) for v in (
            a["resume_posterior_samples"][...,-1],a["mask"],a["measurement"][...,0])]
        rows,vals=simulate(models,torch.as_tensor(x[...,0],device=dev),init,n)
        commit_array(path,vals,source=src,rows=rows,seconds=time.monotonic()-start)
        print('MEMORY_FM',i+1,len(x),len(rows),time.monotonic()-start,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
