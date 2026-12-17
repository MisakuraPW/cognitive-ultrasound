"""One two-scalar calibration; the frozen four-particle update is always evaluated."""
from pathlib import Path
import sys,time
import torch
import numpy as np
from .calibrate_report import setup, references, solve_coefficients
from .belief_equation import matrices
from .predict_core import cold, chart, packed, process_noise, integrate, depth_chart, reveal, generator, crps_parts
from .sequence_belief import choose
from .predict_run import source,tensors,configure,environment,StudentFlow,load
from .preparation.common import atomic_json, read_json, digest
from .cross_lock import artifact, fetch, commit_array
from .evolve_metrics import matches


def joint(previous,y,mask,p):
    # The only image seen here is already sparse. Physical angle is the last axis.
    ids=mask.to(torch.int32).topk(14,dim=1).indices.sort(dim=1).values
    rows=p[ids]
    block=rows.gather(2,ids[:,None].expand(-1,14,-1))
    g=torch.linalg.solve(block+(1-p[0,0])*torch.eye(14,device=p.device,dtype=p.dtype),rows)
    r=(depth_chart(y)-previous).gather(2,ids[:,None].expand(-1,56,-1))
    return (r.double()@g).float()


def shift(z,a,b,alpha,beta):
    return z+((alpha-1)*a+(beta-1)*b)[:,None]


@torch.no_grad()
def rollout(model,x,init,name,p,seed,coeff=None):
    key=generator(x.device,name,'online')
    z=chart(model,cold(model,*init,4,key))
    if seed!='online':
        key=generator(x.device,name,seed)
    # reference, calibrated on the reference evidence, calibrated autonomous
    n=1 if coeff is None else 3
    z=z.expand(n,-1,-1,-1).contiguous()
    rows=[]
    for t in range(1,len(x)):
        s=model.scores(packed(model,z))
        prop=choose(s)
        mask=prop.clone()
        if n==3:
            mask[1]=prop[0]
        y=reveal(x[t:t+1],mask)
        prev=z.mean(1)
        a=joint(prev,y,mask,p)
        eps=process_noise(model,packed(model,z[:1]),key).expand(n,-1,-1,-1)
        raw=chart(model,integrate(model,packed(model,z),y,mask,eps))
        b=raw.mean(1)-prev-a
        if coeff is None:
            z=raw
        else:
            z=torch.cat((raw[:1],shift(raw[1:],a[1:],b[1:],*coeff)))
        drift=((raw-raw.mean(1,keepdim=True))-(z-z.mean(1,keepdim=True))).abs().amax()
        rows.append((prev,a,b,z,mask,prop,s,drift))
    prev,a,b,states,masks,prop,scores,drift=[torch.stack(g) for g in zip(*rows)]
    if not (torch.isfinite(states).all() and torch.isfinite(scores).all() and
            (masks.sum(-1)==14).all() and (prop.sum(-1)==14).all() and drift.max()<2e-5):
        raise ValueError('nonfinite, invalid budget or particle deformation')
    if n==3 and (not torch.equal(masks[:,0],masks[:,1]) or not (prop[0]==prop[0,0]).all()):
        raise ValueError('paired histories')
    return prev,a,b,states,masks,prop,scores,drift.max()


def normal_eq(truth,prev,a,b,masks):
    y=torch.stack([a,b,truth-prev],-1).transpose(1,2)[~masks].reshape(-1,3).double()
    return (y.T@y).cpu().numpy(),len(y)


def mechanism(m,a,b,target,mask):
    y=target-m
    update=a+b
    cols=torch.arange(112,device=mask.device)
    dist=(cols[None,:,None]-cols[None,None,:]).abs().masked_fill(~mask[:,None,:],112).amin(2)
    vals=torch.stack([update**2,a**2,b**2,update*a,y**2,(y-a)**2,(y-update)**2],-1).double().sum(1)
    out={}
    for key,g in [('all',dist>=0),('free',dist>0)]+[(str(i),dist.clamp_max(4)==i) for i in range(5)]:
        n=int(g.sum())
        out['support_'+key]=n
        if n==0:
            continue
        u,v,r,uv,old,analytic,actual=vals[g].sum(0).tolist()
        if v>0 and u>0:
            out['cos_'+key]=uv/(u*v)**.5
        out['explained_'+key]=1-r/max(u,1e-30)
        out['analytic_'+key]=1-analytic/max(old,1e-30)
        out['extra_'+key]=(analytic-actual)/max(old,1e-30)
    return out


def assess(run,x,coeff,seed):
    m,a,b,z,mask,prop,scores,drift=run
    target=depth_chart(x[1:])
    ref=z[:,0]
    # Apply the offset once on the unmodified F0 trajectory without feeding it back.
    single=shift(ref,a[:,0],b[:,0],*coeff)
    rows=[]
    for label,i in [('reference',0),('single',0),('fixed',1),('auto',2)]:
        pred=single if label=='single' else z[:,i]
        free=~(mask[:,i]|mask[:,0])
        def quality(w):
            e=w.mean(1)-target
            return torch.stack([v.mean(1).mul(free).sum(1)/free.sum(1)
                       for v in [e.square(),e.abs(),crps_parts(w,target)[0]]],1)
        q=quality(pred)
        diff=q-quality(ref)
        row=dict(arm=label,seed=seed,drift=float(drift),outside=float((pred.abs()>1).float().mean()))
        for j,k in enumerate(('mse','mae','crps')):
            row[k]=float(q[:,j].mean())
            row['d_'+k]=float(diff[:,j].mean())
            row['late_d_'+k]=float(diff[-16:,j].mean())
        if label!='single':
            row.update(matches(prop[:,i].cpu().numpy(),prop[:,0].cpu().numpy()))
            row.update(mechanism(m[:,i],a[:,i],b[:,i],target,mask[:,i]))
        rows.append(row)
    return rows


def main(out,data):
    parent,base,c,info,w=setup(out,data)
    dev=configure(False,3)
    model=StudentFlow('a-large',stable=True)
    model.load_state_dict(load(base/'selected.pt')['model'],strict=True)
    model.to(dev).eval().requires_grad_(False)
    p=torch.as_tensor(matrices(w)[0]['joint'],device=dev,dtype=torch.float64)
    atomic_json(out/'torch.json',environment(dev))
    g=np.zeros((3,3))
    total=0
    for i,n in enumerate(c['groups']['train'][:32]):
        path=out/'fit'/f'{i}.json'
        if not path.exists():
            x,init=tensors(source(parent,c,data,n),dev)
            prev,a,b,_,masks,*_=rollout(model,x[:64],init,n,p,'online')
            gram,count=normal_eq(depth_chart(x[1:64]),prev[:,0],a[:,0],b[:,0],masks[:,0])
            atomic_json(path,dict(gram=gram,count=count))
        r=read_json(path)
        g+=np.array(r['gram'])
        total+=r['count']
        print('CALIBRATE_FIT',i+1,total,flush=True)
    fit=dict(**solve_coefficients(g),pixels=total,gram=g.tolist())
    path=out/'coefficients.json'
    if path.exists() and read_json(path)!=fit:
        raise ValueError('fit changed')
    atomic_json(path,fit)
    print('CALIBRATE_COEFFICIENTS',fit,flush=True)
    for i,n in enumerate(info['names']):
        x,a,source_id=references(out,data,info,n)
        path=artifact(out,'fm',n)
        ident=digest([source_id,fit])
        if fetch(path,ident) is not None:
            continue
        x=torch.as_tensor(x[...,0],device=dev)
        init=[torch.as_tensor(v[None],device=dev) for v in
              (a['resume_posterior_samples'][...,-1],a['mask'],a['measurement'][...,0])]
        start=time.monotonic()
        rows,values=[],{}
        for seed in ('online','alternate'):
            result=rollout(model,x,init,n,p,seed,fit['bounded'])
            rows.extend(assess(result,x,fit['bounded'],seed))
            for k,j in [('reference',0),('auto',2)]:
                values[seed+'_'+k]=torch.cat((init[1],result[4][:,j])).cpu().numpy()
        commit_array(path,values,source=ident,rows=rows,seconds=time.monotonic()-start)
        print('CALIBRATE_FM',i+1,len(x),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
