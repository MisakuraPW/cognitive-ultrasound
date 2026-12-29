"""Frozen EchoNet forking experiment. New histories are created only by the parent."""
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from cognitive_ultrasound.field_data import buckets,cohort,stream,load,sha,log
from cognitive_ultrasound.field_model import Engine,Field,masked
from cognitive_ultrasound.field_mechanism import write_json,write_rows
from cognitive_ultrasound.rb_model import ld
from .flow import (EchoPath,mesh,energy_parts,read_scores,scrambled,
                   candidates,delta,pair_gap,outcomes)
from .audit import Fits,summary,paired

LOCKS={
 'fresh_TD':('factor811/TD/gain','1f5d258a8968079b6994268b3aee8099afc2f69d8eaf9b60e85d680e695619df'),
 'fresh':('field/fresh-s811-2075143','57d9d12f4ad89c0b3ea6360509ce288bb360acbb225e452debd0517519e17f03'),
 'direct':('field/direct-s811-2075817','12220d27d9b8b5559bd37bd678ecd2c5700affe91b6b10b4164eddce9596052e'),
 'carry':('field/carry-s811-2075144','a92cfaf2c56df040a3c4293ee70a5f947e41ebc830964c8f30c00d2a6ef55cd6')}
CASES="371adef81506864b954581fb9255a569eea5e31fdefed6b3a72a6b1a4e5d3bde"
CAL=('E1','E2','E4','E8','H2','H4','H8')
STEPS=CAL+('L4','R4','H16','H32')
BATCH=16


def checkpoint(root,key,device):
    directory,digest=LOCKS[key]
    parent=root/directory
    lock=json.loads((parent/'locked.json').read_text())
    cfg=json.loads((parent/'protocol.json').read_text())
    w=parent/'best.pt'
    if not (sha(w)==lock['sha256']==digest and cfg['index']==CASES and cfg['mode']==key):
        raise ValueError('invalid checkpoint '+key)
    net=Engine(key)
    p=load(w)
    if ('epoch' in p and p['epoch']!=lock['epoch']) or not all(torch.isfinite(t).all() for t in p['net'].values()):
        raise ValueError('invalid parameters')
    net.load_state_dict(p['net'],strict=True)
    return net.to(device).eval().requires_grad_(False)


def dataset(root,out,data):
    source=root/LOCKS["fresh_TD"][0]/"lengths.json"
    if not (out/"lengths.json").exists():
        shutil.copyfile(source,out/"lengths.json")
    names,lengths,sig=cohort(out,data)
    if sig!=CASES:
        raise ValueError("cohort mismatch")
    return names,lengths


def batches(data,names,lengths,split,d,batch=BATCH):
    plan=buckets(lengths[split],811,0,batch)
    for i,a,ns,frames in stream(data,split,names,lengths,plan,0,d,batch=batch,span=1):
        idx=plan[i]
        b=len(idx)
        if frames!=sum(lengths[split][j] for j in idx):
            raise ValueError("stream mismatch")
        yield i,torch.tensor(idx,device=d),a[1:-1,:b],ns[:b]


def rand(device,n,no,k=4):
    g=torch.Generator(device=device).manual_seed(no)
    def draw(d=2):
        i=torch.randint(0,k,(n,k),device=device,generator=g)
        e=torch.randn(n,k,2,d,56,112,device=device,generator=g)
        return e,i
    return draw


def top(scores):
    ix=scores.topk(14,dim=1,sorted=False).indices
    return torch.zeros_like(scores,dtype=torch.bool).scatter(1,ix,True)


def crps(x,y):
    k=x.size(1)
    s=x.sort(1).values
    w=(2*torch.arange(k,device=x.device)+1-k)[None,:,None,None,None]
    # Empirical CDF score, for the finite ensembles as deployed.
    return ((x-y[:,None]).abs().mean(1)-(s*w).sum(1)/(k*k)).flatten(1).mean(1)


def aggregate(z,dm):
    return (dm@z.transpose(1,2))/dm.abs().sum(-1,keepdim=True).clamp_min(1)*2.


def warm_classes(net,path,u,eps,idx,shift,fit=False,extra=False,record=None):
    for name in CAL if fit else STEPS:
        yield name,path(u,name,record if name=='E2' else None),'full'
    if not fit:
        # Independent seeds, and PK=8 comparisons. Common first two/four innovations.
        yield 'K2E4',path(u[:,:2],'E4'),'full'
        yield 'K8E1',path(torch.cat([u,path.start(eps,idx)],1),'E1'),'full'
        alt=path.start(eps,idx)
        yield 'seedB',path(alt,'E2'),'full'
        if extra:
            yield 'H64',path(u,'H64'),'full'


def evaluate_event(net,y,mask,old,b,memory,parent_score,eps,idx,eps2,idx2,flip,shift,fit=False,
                   trace=False):
    """No target or future observed value is an input to this function."""
    path=EchoPath(net,y,mask,old)
    src=path.start(eps,idx)
    masks=candidates(parent_score,flip)
    dm=delta(masks)
    fields={}
    scores={}
    features={}
    event={}
    curve=[]
    power=[]
    def record(t,h,p,k,q):
        power.append(energy_parts(p,k,h,q))
    for name,state,arm in warm_classes(net,path,src,eps2,idx2,shift,fit,record=record):
        score,desc=read_scores(net.policy,state,arm)
        if name in CAL:
            features[name]=torch.cat((pair_gap(score,dm)[:,:,None],aggregate(desc,dm)),2)
        if name=='E2':
            # Refit mean, means + marginal scales and full descriptors with the same
            # architecture and no access to the full-model score in restricted arms.
            features["all"]=aggregate(desc,dm)
            for view in ('mean','marginal'):
                scores[view],d=read_scores(net.policy,state,view)
                features[view]=aggregate(d,dm)
            if not fit:
                scores["global"]=net.policy(scrambled(state,torch.ones_like(shift)))
                scores["column"]=net.policy(scrambled(state,shift))
                scores["uncoupled"]=net.policy(state._replace(forecast=state.forecast.roll(1,1)))
                scores["center"]=net.policy(path.finish(torch.zeros_like(src)))
        if not fit:
            scores[name]=score
            fields[name]=state.forecast
    if fit:
        return masks,features,{},{}
    ref=fields['H32']
    refmask=top(scores['H32'])
    for key,s in scores.items():
        event['gap_'+key]=pair_gap(s,dm)
        event['swap_'+key]=(top(s)&~refmask).float().sum(-1)
    for key,state in fields.items():
        event["spread_"+key]=state.var(1,correction=0).mean((1,2,3))
        if state.shape==ref.shape and key!='seedB':
            event["rmse_"+key]=(state-ref).square().flatten(1).mean(1).sqrt()
    # The actual two-step displacement is audited before output clipping.
    for j in ('energy','center','inner','variance','quadratic','linear','dvar'):
        event['z_'+j]=(power[0][j]+power[1][j])*.5
        for step in (0,1):
            event[f'z_{j}_{step}']=power[step][j]
    event['z_var_identity']=torch.maximum(power[0]['error'],power[1]['error'])
    event['z_global_delta']=(scores['global']-scores['E2']).abs().amax(-1)
    event['z_projection']=((memory.image-y).abs()*mask[:,None]).flatten(1).amax(1)
    event["z_observed"]=mask.float().sum(1)
    event['z_parent_overlap']=(top(scores['E2'])&top(parent_score)).float().sum(-1)
    event['z_pair_width']=dm.abs().sum(-1).sum(-1)
    event['z_dev']=((fields["E2"]-path.ctr[:,None,1]).mean(1)).square().flatten(1).mean(1).sqrt()
    # Equal source, old state, location set. Knock out only the final measured value
    # by substituting the prediction at those locations. This is a zero-innovation
    # intervention, not a second patient and not a no-measurement posterior.
    from cognitive_ultrasound.rb_model import merge
    null=EchoPath(net,masked(merge(old.forecast.mean(1)),mask),mask,old)
    z=null(null.start(eps,idx),'E2')
    scores0=net.policy(z)
    event['gap_prior_read']=pair_gap(scores0,dm)
    event['z_nu_action']=(top(scores0)&~top(scores['E2'])).float().sum(-1)
    change=fields["E2"]-z.forecast
    event['z_nu_center']=change.mean(1).square().flatten(1).mean(1)
    event['z_nu_form']=change.var(1,correction=0).flatten(1).mean(1)
    event['z_nu_energy']=change.square().flatten(1).mean(1)
    event['z_nu_sd']=(fields["E2"].std(1,correction=0)-z.forecast.std(1,correction=0)).square().flatten(1).mean(1)
    if trace:
        # Prespecified validation trace only. Project paired particles onto two
        # fixed depth-averaged candidate readings, keeping labels along the curve.
        edge=masks[:,0]&~masks[:,0].flip(1)
        def add(u):
            means=(path.ctr[:,None,1,0]+u[:,:,1,0]).mean(2)
            curve.append(means@edge.float().transpose(1,2))
        add(src)
        def tick(t,h,x,k,z):
            add(z)
        fine=path(src,'H64',tick)
        event["z_fine_rmse"]=(ref-fine.forecast).square().flatten(1).mean(1).sqrt()
        event["z_fine_swap"]=(top(net.policy(fine))&~refmask).float().sum(-1)
        event["trace"]=torch.stack(curve,1)
        event["columns"]=edge.float().argmax(-1)
    return masks,features,event,fields


def event(net,y,mask,old,b,memory,parent_score,eps,idx,eps2,idx2,flip,shift,
          y0,y1,e_replay,i_replay,fit=False,fits=None,trace=False):
    masks,features,ev,fields=evaluate_event(net,y,mask,old,b,memory,parent_score,eps,idx,
                                           eps2,idx2,flip,shift,fit,trace)
    # Commit the scores *before* the first future read. Readout and history remain canonical.
    if not fit:
        for k,v in fits.predict(features).items():
            ev["gap_"+k]=v
    losses=outcomes(net,b,memory,masks,y0,y1,e_replay,i_replay)
    if fit:
        features["response"]=losses["dual"][:,:,1]-losses["dual"][:,:,0]
        return features
    for k,v in losses.items():
        ev["loss_"+k]=v
    truth=ld(y1)
    for k,v in fields.items():
        ev["crps_"+k]=crps(v,truth)
    return ev


def savepart(dst,rows):
    with dst.with_suffix(".partial").open("wb") as f:
        np.savez(f,**rows)
    dst.with_suffix(".partial").replace(dst)


def collect(rows):
    keys=list(rows[0])
    # A separate validity mask eliminates padding without recurrent CUDA syncs.
    return {k:torch.cat([r[k] for r in rows],0) for k in keys}


def data_seed(split,i):
    return (('train','val','test').index(split)+1)*10**9+i*100000


def at_batch(net,ids,x,ns,split,i,fits,trace=False):
    fit=split=='train'
    d,n=ids.device,len(ids)
    seed=data_seed(split,i)
    base=rand(d,n,seed)
    independent=rand(d,n,seed+1)
    other=rand(d,n,seed+2)
    replay=rand(d,n,seed+3)
    noise=torch.Generator(device=d).manual_seed(seed+4)
    rows=[]
    b=mem=None
    previous=None
    max_t=len(x)
    for t in range(max_t):
        mask=net.policy.cold_mask.expand(n,-1) if b is None else top(parent_score)
        y=masked(x[t],mask)
        old=b
        b,mem,*_=net.receive(y,mask,b,mem,*base(),False)
        parent_score=net.policy(b)
        if t==0 or t+1>=max_t:
            continue
        # Every train video is fully rolled out. One preassigned event in every
        # 8-frame block goes to the train-only probes, plus t=1 for short videos.
        if fit and t!=1 and (t-1)%8:
            continue
        flip=torch.rand(n,2,device=d,generator=noise)>.5
        shift=torch.randint(4,(n,112),device=d,generator=noise)
        r=event(net,y,mask,old,b,mem,parent_score,*independent(),*other(),flip,shift,x[t],x[t+1],
                *replay(),fit=fit,fits=fits,trace=trace)
        r["valid"]=(ns>t+1)
        if not fit:
            r["case"]=ids
            r["t"]=torch.full_like(ids,t)
        rows.append(r)
    z=collect(rows)
    valid=z.pop("valid")
    return {k:v[valid] for k,v in z.items()}


def timing(net,x,out):
    # Single-case warm update and decision, including conditioning and source,
    # without file IO, random number generation, reader or cold state.
    y=x[0,:1]
    m=net.policy.cold_mask
    e,i=rand(y.device,1,303)()
    b,_=net.flow(masked(y,m),m,None,e,i)
    m=net.policy.choose(b)[0]
    y=masked(x[1,:1],m)
    rows=[]
    for solver in STEPS:
        def collect_once():
            path=EchoPath(net,y,m,b)
            return net.policy.choose(path(path.start(e,i),solver))
        for j in range(6):
            collect_once()
        markers=[torch.cuda.Event(enable_timing=True) for j in range(41)]
        for j in range(40):
            markers[j].record()
            collect_once()
        markers[-1].record()
        torch.cuda.synchronize()
        t=[a.elapsed_time(b) for a,b in zip(markers,markers[1:])]
        rows.append(dict(solver=solver,nfe=int(solver[1:]),n=len(t),p50_ms=np.median(t),
                         p90_ms=np.percentile(t,90),avg_ms=np.mean(t)))
    write_rows(out/"probe_timing.csv",rows)


def train_probes(net,d,data,names,lengths,out):
    f=Fits()
    start=0
    if (out/"train.pt").exists():
        old=load(out/"train.pt")
        start,f.n=old["start"],old["n"]
        f.sums={k:v.numpy() for k,v in old['g'].items()}
    plan=buckets(lengths['train'],811,0,BATCH)
    t0=time.monotonic()
    for i,a,ns,count in stream(data,'train',names,lengths,plan,start,d,batch=BATCH,span=1):
        idx=plan[i]
        valid=len(idx)
        batch=at_batch(net,torch.tensor(idx,device=d),a[1:-1,:valid],ns[:valid],"train",i,f)
        f.add(batch)
        if i%10==0 or i==len(plan)-1:
            from cognitive_ultrasound.field_data import save
            save(out/"train.pt",dict(start=i+1,n=f.n,g={k:torch.from_numpy(v) for k,v in f.sums.items()}))
            log("ridge",step=i+1,total=len(plan),comparisons=f.n,elapsed=round(time.monotonic()-t0,1))
    if f.n!=2*sum((x-3)//8+1 for x in lengths["train"]):
        raise ValueError("training anchors")
    w=f.lock(d)
    write_json(out/"heads.json",dict(train_comparisons=f.n,train_cases=len(names['train']),
                     frames=sum(lengths['train']),ridge=f.reg,weights=w))
    return f


@torch.inference_mode()
def main(out,root,data,d):
    net=checkpoint(root,"fresh_TD",d)
    names,lengths=dataset(root,out,data)
    fits=train_probes(net,d,data,names,lengths,out)
    result=dict(train_frames=sum(lengths['train']),pairs=fits.n,lock=LOCKS["fresh_TD"][1],
                head_sha=sha(out/"heads.json"))
    for split in ("val","test"):
        folder=out/split
        folder.mkdir(exist_ok=True)
        t0=time.monotonic()
        for i,ids,x,ns in batches(data,names,lengths,split,d):
            dst=folder/f"part{i:03d}.npz"
            if dst.exists():
                continue
            # Validation sentinels span the entire ordered duration range.
            trace=split=="val" and i in (1,8,16,24,30)
            if split=="val" and i==0:
                timing(net,x,out)
            z=at_batch(net,ids,x,ns,split,i,fits,trace=trace)
            rows={k:v.cpu().numpy() for k,v in z.items()}
            if not np.all(rows["z_observed"]==14) or not np.all(rows["z_pair_width"]==8):
                raise ValueError("invalid action")
            if trace:
                savepart(folder/f"trace{i:03d}.npz",{k:rows[k] for k in ("case","t","trace","columns",
                             "gap_H32","gap_E2","gap_E1","loss_dual","z_fine_swap","z_fine_rmse")})
                for k in ("trace","columns","z_fine_rmse","z_fine_swap"):
                    del rows[k]
            savepart(dst,rows)
            log("sweep",split=split,batch=i+1,events=len(rows['case']),elapsed=round(time.monotonic()-t0,1))
        result[split]=summary(folder,len(names[split]),[v-2 for v in lengths[split]])
        if split=="val":
            z=[]
            for p in sorted(folder.glob("trace*.npz")):
                with np.load(p,allow_pickle=False) as t:
                    z.append(np.stack([t["z_fine_swap"],t["z_fine_rmse"]],1))
            check=np.concatenate(z,0)
            result["sentinel"]=dict(events=len(check),swap=float(check[:,0].mean()),
                                    rmse=float(check[:,1].mean()))
        write_json(out/"result.json",result)
        log("scored",**result[split])
    return result
