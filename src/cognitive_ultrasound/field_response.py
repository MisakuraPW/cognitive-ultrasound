"""Frozen, full-validation mechanism experiments. No test selection, no parameter updates.

Three studies are deliberately different. 'histories' crosses action histories
and independent inference randomness on the same truth. 'count' varies the
ensemble in closed loop. 'law' independently resamples from one *fixed*
conditional flow, on the natural four-particle history. These are properties of
this estimator, not observations of a ground-truth Bayesian posterior.
"""
import hashlib
import json
import os
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .field_data import load,sha,cohort,buckets,stream,log
from .field_model import Field,Engine,masked
from .field_mechanism import write_json,write_rows
from .field_train import configure
from .rb_model import ld,merge

CLOSED=(2,4,8,16)
FIXED=(2,4,8,16,32,64,128)
PROBES=("histories","count","law")


def reference_angles(source,index):
    """Frozen angular coordinates from the training fold. Never fitted on a measured trial."""
    file=source/"basis.npz"
    if not file.is_file() or not (source/"complete.json").is_file():
        raise ValueError("complete the angular reference on the training cohort")
    with np.load(file,allow_pickle=False) as f:
        U,signature=f["axes"],str(f["signature"])
    if (signature!=index or U.shape!=(7,112,2) or
            not np.allclose(U.transpose(0,2,1)@U,np.eye(2),atol=1.e-8,rtol=1.e-8)):
        raise ValueError("wrong motion reference")
    return U


ANGLE_TERMS=("truth","mean","prediction","correction","sd","available","acquired","local_update")


class HistorySpectrum:
    """Accumulate independent-fold angular matrices; hold no images across batches."""
    def __init__(self):
        self.moment=np.zeros((2,len(ANGLE_TERMS),7,112,112),dtype=np.float64)
        self.count=np.zeros((2,len(ANGLE_TERMS)),dtype=np.int64)
        self.indices=()

    def record(self,j,key,gram):
        k=ANGLE_TERMS.index(key)
        fold=self.indices[j]%2
        self.moment[fold,k]+=gram
        self.count[fold,k]+=1

    def save(self,path,progress):
        # Cursor and matrices change atomically to avoid double-counting a restart.
        tmp=path.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f,moment=self.moment,count=self.count,
                     progress=np.asarray(json.dumps(progress,allow_nan=False)))
        os.replace(tmp,path)

    def restore(self,path):
        with np.load(path,allow_pickle=False) as item:
            self.moment[:]=item["moment"]
            self.count[:]=item["count"]
            task=json.loads(str(item["progress"]))
        for q in range(2):
            n=sum(r["case"]%2==q for r in task["records"])
            if not np.all(self.count[q]==n):
                raise ValueError("spectral history and cursor disagree")
        return task

    def finish(self,n):
        from .field_spectrum import cross_energy,spectra,r90,DIMS
        if not (np.all(self.count[0]==(n+1)//2) and np.all(self.count[1]==n//2)):
            raise ValueError("missing profiles")
        a,b=self.moment/n
        power=cross_energy(a,b)+cross_energy(b,a)
        best=spectra(a+b).sum(-2)
        stats={}
        for name,exact,p in zip(ANGLE_TERMS,best,power,strict=True):
            mass=p.sum()
            np.testing.assert_allclose(exact.sum(),mass,rtol=1.e-8,atol=1.e-12)
            stats[name]=dict(estimated_r90=r90(p),pooled_r90=r90(exact),
                mass=float(mass/(7*112)),
                **{f"general{k}":float(p[:k].sum()/max(mass,1.e-25)) for k in DIMS})
        return stats

def radial_profile(trace,U,bank=None,idx_in_batch=None):
    """First 7, next 24 and later warm increments; orthogonal is not synonymous with static."""
    from .field_spectrum import angular_stats
    ans={}
    for name,data in trace.items():
        values,matrices=angular_stats(data,U)
        if bank is not None:bank.record(idx_in_batch,name,matrices[-1])
        ans.update({name+"_"+k:v for k,v in values.items()})
        # A common set of r slots per depth band. An oracle for this single history.
        e=np.linalg.eigvalsh(matrices[-1])[:,::-1].clip(min=0.).sum(0)
        if e.sum()>1.e-20:
            ans[name+"_orth_r90"]=int(1+(np.cumsum(e)<.9*e.sum()).sum())
        else:
            ans[name+"_orth_r90"]=0
    return ans


def location_metrics(mask,truth,prior,base,without,full):
    """Per-frame contributions. Divide by the matching mass only after averaging.

    An absent distance band contributes no mass and no squared error. Supports
    differ across strategies. These are conditional descriptions only.
    """
    from .rb_multiscale import distances
    px=(12*distances(mask)).round()
    hits=torch.stack([px==1,px==2,px==3,(px>=4)&(px<=5),(px>=6)&(px<=8),px>=9],1).float()
    e=torch.stack([(truth-q).square().mean(1) for q in (prior,base,without,full)],-1)
    scale=mask.size(1)
    values=torch.cat([hits.mean(2,keepdim=True),hits@e/scale],-1)
    return {f"distance_{i}_{k}":values[:,j,r] for j,i in enumerate((1,2,3,4,6,9))
            for r,k in enumerate(("mass","prior","local","zero","after"))}


def select(b,sub):
    return Field(*(v[sub] for v in b))


def mask_mean(x,mask):
    # Each frame has its own actual denominator, even when the two actions differ.
    return (x.mean(-2)*mask).sum(-1)/mask.sum(-1).clamp_min(1)


def split_energy(four,mask):
    """Balanced two-factor decomposition. (A,x),(A,y),(B,x),(B,y)."""
    a,b,c,d=four
    axes=((a+b-c-d)*.25,(a+c-b-d)*.25,(a-b-c+d)*.25)
    return torch.stack([mask_mean(q.square(),mask) for q in axes],-1)


def field_noise(x,b,d,k,g):
    # Derive a nested sequence of draws. Varying K does not advance this RNG.
    u=torch.rand((b,k),device=x.device,generator=g)
    e=torch.randn((b,k,2,1,x.size(-2)//2,x.size(-1)),device=x.device,generator=g)
    if d==2:
        e=torch.cat([e,torch.randn(e.shape,device=x.device,generator=g)],3)
    return u,e


def idx(u,k):
    return (u*k).long().clamp_max(k-1)


def roi(z):
    # mean over both spatial axes, never over batch or particle indices
    return z.mean((-2,-1))


def vector_rank(s):
    # Time increments are not spatially or temporally re-centered.
    gram=s@np.swapaxes(s,-1,-2)
    power=np.linalg.eigvalsh(gram.astype('d'))[...,::-1].clip(min=0.)
    mass=power.sum(-1,keepdims=True)
    p=power/np.maximum(mass,1.e-26)
    valid=mass[...,0]>1.e-24
    return (np.where(valid,(p.cumsum(-1)<.9).sum(-1)+1,0),
            np.where(valid,1/(p**2).sum(-1).clip(min=1.e-24),0.),
            p[...,:5].sum(-1))


def render_ranks(traces,n):
    result={}
    for k,a in traces.items():
        rows=a[:n].reshape(n,-1).astype("d")
        for m,value in zip(("r90","effective","top5"),vector_rank(rows)):
            result[k+"_"+m]=float(value)
    return result


def member_diagnostics(x,truth,mask):
    """Both scores on the same unordered, deterministic or stochastic four-tuple."""
    if x.size(1)!=4:raise ValueError("expected four members")
    lo,u,v,hi=x.sort(dim=1).values.unbind(1)
    pair=3*(hi-lo)+(v-u)
    error=(x-truth[:,None]).abs().mean(1)
    def avg(z):return mask_mean(z,~mask)
    fair=avg(error-pair/12)
    empirical=avg(error-pair/16)
    return dict(fair_crps=fair,empirical_crps=empirical,
                gap_exact=avg(pair/48),span=avg(hi-lo),
                inside=avg(((lo<truth)&(truth<hi)).float()),
                extremes=avg((x.abs()>=1.5-1.e-6).float().mean(1)),
                inner_span=avg(v-u),abs_member=avg(error))


def metrics_ledger(prior,base,center,post,prev,truth,m):
    x=truth
    p=prior
    q=post.mean(1)
    a=p-prev
    b=q-p
    r=x-q
    miss=~m
    def avg(z):return mask_mean(z,miss)
    def square(z):return avg(z.square())
    variance=post.var(1,unbiased=True)
    return dict(prior=square(x-p),local=square(x-base),center=square(x-center),
                after=square(r),update=square(b),defect=2*avg(r*b),
                drift=roi(a.square()),evidence=roi(b.square()),
                cross=2*roi(a*b),step=roi((q-prev).square()),
                variance=avg(variance),noise_floor=avg(variance)/post.size(1))


def outcome(net,x,n,rng,save_series=False):
    """No future input, no sampling templates, one trajectory per K."""
    b=len(n)
    states={k:(None,None) for k in CLOSED}
    values=[]
    for t,truth in enumerate(x):
        u,e=field_noise(x,b,net.flow.d,max(CLOSED),rng)
        row={}
        masks={}
        low=ld(truth)[:,0]
        for k in CLOSED:
            old,s=states[k]
            m=net.policy.cold_mask.expand(b,-1) if not t else net.policy.choose(old)[0]
            particle,r,late,_,ctx=net.receive(masked(truth,m),m,old,s,e[:,:k],idx(u[:,:k],k),t>=2)
            states[k]=(particle,r)
            masks[k]=m
            def db(diff):
                return 10*torch.log10(4/roi(diff.square()).clamp_min(1.e-12))
            def miss(diff):return mask_mean(diff.square(),~m)
            immediate=db(truth-r.image)
            if t:
                delay=immediate*(n==t+1)
                if t>=2:
                    delay=delay+db(x[t-1]-late)
            else:
                delay=immediate
            z=particle.post[:,:,0]
            post=z.mean(1)
            prior=ctx[0][:,0]
            spread=z.var(1,unbiased=True)
            row.update({f"{name}_{k}":v for name,v in dict(
                       now=immediate,late=delay,prior=miss(prior-low),after=miss(post-low),
                       variance=mask_mean(spread,~m),age=particle.age.mean(1),
                       observed=((truth-r.image).abs()*m[:,None]).amax((1,2))).items()})
        for k,m in masks.items():
            row[f"same_{k}"]=(m&masks[4]).float().sum(1)
        values.append(torch.stack(list(row.values()),-1))
    return pack(values,row,n,(),save_series,all_frames=("now_","late_","observed_"))


def pack(values,keys,n,trace,save_series,all_frames=(),next_frame=(),axes=None,bank=None):
    x=torch.stack(values).double().cpu().numpy()
    if not np.isfinite(x).all():
        raise FloatingPointError("nonfinite response")
    seqs={}
    if trace:
        for key,values in trace.items():
            seqs[key]=torch.stack(values).cpu().numpy()
    rows=[]
    for j,size in enumerate(n.tolist()):
        if not size:break
        vals=x[:size,j]
        row=dict(frames=size)
        for p,name in enumerate(keys):
            begin=0 if name.startswith(all_frames) else 1
            end=size-int(name.startswith(next_frame))
            row[name]=float(vals[begin:end,p].mean())
        if trace:
            paths={k:v[:size-1,j] for k,v in seqs.items()}
            row.update(render_ranks(paths,size-1))
            if axes is not None:
                row.update(radial_profile(paths,axes,bank,j))
            for section,subset in (("start",slice(1,17)),("end",slice(-16,None))):
                for key in ("prior","after","update","defect","history","seed","interaction",
                            "forecast_error","age","never","motion","variance","same"):
                    row[section+"_"+key]=float(vals[subset,list(keys).index(key)].mean())
        if save_series:
            # Per-frame scalar records only. No echo images or filenames.
            row["series"]={k:vals[:,p].tolist() for p,k in enumerate(keys)}
        rows.append(row)
    return rows

def histories(net,x,n,rng,save_series=False,axes=None,bank=None):
    """Two endogenous paths plus a crossed replay; same noise inside each pair.

    At every frame the actions of paths A and B come from their own previous
    states. Four *other* paths are forced to use A or B with common noise x or
    y that was not used to choose those actions. A final two one-step probes
    change the low-frequency observation, never the persistent paths.
    """
    b=len(n)
    old=None
    d=net.flow.d
    values=[]
    traces={s:[] for s in ANGLE_TERMS}
    ever=torch.zeros((b,x.size(-1)),device=x.device,dtype=torch.bool)
    for t,truth in enumerate(x):
        if old is None:
            m=net.policy.cold_mask.expand(2*b,-1)
        else:
            m=net.policy.choose(select(old,slice(2*b)))[0]
        a,alt=m.chunk(2)
        ever=ever|a
        m=torch.cat([a,alt,a,a,alt,alt])
        u,e=field_noise(x,4*b,d,4,rng)
        u,e=torch.cat([u,u[2*b:]]),torch.cat([e,e[2*b:]])
        ix=idx(u,4)
        low=ld(truth)[:,0]
        obs=masked(truth.repeat(6,1,1),m)
        z,ctx=net.flow(obs,m,old,e,ix)
        prior,base,ctr=[v[:b] for v in ctx[:3]]
        post=z.post[:b,:,0]
        q=post.mean(1)
        if t:
            before=old.post[:b,:,0].mean(1)
            sd=old.post[:b,:,0].std(1,unbiased=False)
            prev=ld(x[t-1])[:,0]
            # Change only the low component on selected columns. Keep actual
            # high-frequency data even in the low-innovation-zero condition.
            delta=(prior[:,0]-low)*a[:,None]
            dy=delta.repeat_interleave(2,1)
            y=obs[:b]
            yy=torch.cat([y+dy,y+.5*dy])
            history=Field(*(torch.cat([v[:b],v[:b]]) for v in old))
            sim,_=net.flow(yy,a.repeat(2,1),history,e[:b].repeat(2,1,1,1,1,1),
                           ix[:b].repeat(2,1))
            no,half=sim.post[:,:,0].mean(1).chunk(2)
        else:
            before=q
            sd=post.std(1,unbiased=False)
            prev=low
            no=half=q
        p=prior[:,0]
        if t:
            available=low-p
            acquired=available*a[:,None]
            local_update=torch.where(a[:,None],low,base[:,0])-p
            for key,val in zip(traces,(low-prev,q-before,p-before,q-p,
                                       post.std(1,unbiased=False)-sd,available,
                                       acquired,local_update),strict=True):
                traces[key].append(val)
        row=metrics_ledger(p,base[:,0],ctr[:,0,0],post,before,low,a)
        row.update(member_diagnostics(post,low,a))
        row.update(location_metrics(a,low,p,base[:,0],no,q))
        replay=z.post[2*b:,:,0].mean(1).view(4,b,*q.shape[1:])
        shared=~(a|alt)
        fitted=split_energy(replay,shared)
        f=z.forecast[2*b:,:,0].mean(1).view(4,b,*q.shape[1:])
        forecast=split_energy(f,torch.ones_like(a))
        var_replay=z.post[2*b:,:,0].std(1,unbiased=False).view(4,b,*q.shape[1:])
        v=split_energy(var_replay,shared)
        for i,k in enumerate(("history","seed","interaction")):
            row[k]=fitted[:,i]
            row["forward_"+k]=forecast[:,i]
            row["std_"+k]=v[:,i]
        def err(y):return mask_mean(y.square(),~a)
        joint=z.forecast[:b,:,0]
        distance=q-no
        row.update(motion=roi((low-prev).square()),motion_align=roi((q-before)*(low-prev)),
                   previous_error=err(before-low),forecast_error=roi((p-low).square()),
                   same=(a&alt).sum(1).float(),common=shared.sum(1).float(),
                   age=z.age[:b].mean(1),never=(~ever).float().mean(1),
                   observed_err=mask_mean((q-low).abs(),a),
                   innovation=mask_mean((p-low).square(),a),zero_mse=err(no-low),
                   half_mse=err(half-low),change=err(distance),curvature=err(half-.5*(q+no)),
                   conditional_defect=2*mask_mean((low-q)*distance,~a),
                   covariance=mask_mean(((post-q[:,None])*(joint-joint.mean(1,keepdim=True))).sum(1)/3,~a),
                   action_gap=mask_mean((q-z.post[b:2*b,:,0].mean(1)).square(),shared))
        values.append(torch.stack(list(row.values()),-1))
        old=z
    answer=pack(values,row,n,traces,save_series,axes=axes,bank=bank)
    for record in answer:
        for diff in (record["after"]-record["prior"]+record["update"]+record["defect"],
                     record["after"]-record["zero_mse"]+record["change"]+record["conditional_defect"],
                     record["step"]-record["drift"]-record["evidence"]-record["cross"]):
            if abs(diff)>1.e-6:
                raise ArithmeticError("unbalanced posterior change")
        if abs(record["empirical_crps"]-record["fair_crps"]-record["gap_exact"])>1.e-6:
            raise ArithmeticError("inconsistent ensemble scores")
        if record["observed_err"]>1.e-7 or record["common"]<net.spec.width-2*net.spec.lines:
            raise ValueError("projection or budget")
    return answer

def sample_risks(z,truth,miss,counts):
    """Average over *every* subset of K within the observed M draws, without enumeration."""
    m=z.size(1)
    mu=z.mean(1)
    var=z.var(1,unbiased=True)
    r=mask_mean((mu-truth).square(),miss)
    v=mask_mean(var,miss)
    return {k:r+v*(1/k-1/m) for k in counts},mu,v


def moment_overlap(x):
    """Two independent halves. Ratio of aggregated moments only, no per-frame rank claim."""
    a,b=x.chunk(2,1)
    a=a-a.mean(1,keepdim=True)
    b=b-b.mean(1,keepdim=True)
    den=a.size(1)-1
    z=a.size(-1)
    product=((a*a).sum((1,2))*(b*b).sum((1,2)))/(z*den)**2
    inner=((a@b.transpose(1,2))**2).sum((1,2))/(z*den)**2
    return product,inner


def distribution(net,x,n,rng,save_series=False):
    if net.flow.variant in ("direct","empirical"):
        raise ValueError("direct has no conditional warm resampling")
    b=len(n)
    d=net.flow.d
    old=None
    values=[]
    # Keep the four-particle path independent of the 128-sample probes.
    other=torch.Generator(device=x.device).manual_seed(rng.initial_seed()+17)
    for t,truth in enumerate(x):
        m=net.policy.cold_mask.expand(b,-1) if not t else net.policy.choose(old)[0]
        miss=~m
        obs=masked(truth,m)
        low=ld(truth)[:,0]
        u,e=field_noise(x,4*b,d,4,rng)
        z,_=net.flow(obs,m,old,e[:b],idx(u[:b],4))
        u,e=field_noise(x,b,d,max(FIXED),other)
        # Repeated conditional draws never replace the four-particle state in the loop.
        sample,_=net.flow(obs,m,old,e,idx(u,4))
        post=sample.post[:,:,0]
        future=sample.forecast[:,:,0]
        risks,mu,v=sample_risks(post,low,miss,FIXED)
        future_truth=ld(x[min(t+1,len(x)-1)])[:,0]
        risk_next,nu,w=sample_risks(future,future_truth,torch.ones_like(m),FIXED)
        row={f"mse_{k}":val for k,val in risks.items()}
        row.update({f"next_mse_{k}":val for k,val in risk_next.items()})
        err=low-mu
        ferr=future_truth-nu
        row.update(actual=mask_mean((low-z.post[:,:,0].mean(1)).square(),miss),
                   post_var=v,next_var=w,spread=mask_mean(post.std(1),miss))
        c=post-mu[:,None]
        a=future-nu[:,None]
        both=min(64,post.size(1)//2)
        # Split covariance overlap for current, forecast and joint state.
        cp=c.flatten(2)
        fp=a.flatten(2)
        for name,y in (("current",cp),("future",fp),("joint",torch.cat([cp,fp],-1))):
            prod,cross=moment_overlap(y)
            row[name+"_tr_product"]=prod
            row[name+"_cov_inner"]=cross
        # Diagnostics compare posterior correlations with realised residual products.
        # Ensemble-mean residuals include one additional Var/M term under iid draws.
        def moment(l,r,e1,e2,region,key):
            cov=(l*r).sum(1)/(post.size(1)-1)
            obs=mask_mean(e1*e2,region)
            model=mask_mean(cov,region)
            row[key+"_target"]=obs
            row[key+"_pred"]=model*(1+1/post.size(1))
            row[key+"_identifiable"]=region.any(1).float()
        for delta in (1,4,16):
            if delta>=x.size(-1):continue
            region=miss[:,:-delta]&miss[:,delta:]
            moment(c[...,:-delta],c[...,delta:],err[...,:-delta],err[...,delta:],region,
                   "offset"+str(delta))
        moment(c,a,err,ferr,miss,"next_pair")
        # Independent halves yield a conditional energy score, including temporal dependence.
        # No log-density assumptions. Normalise Euclidean distances by sqrt(dimension).
        def energy_score(y,true):
            diff=y-true[:,None]
            one=diff.square().mean(-1).sqrt().mean(1)
            two=(y[:,:both]-y[:,both:both*2]).square().mean(-1).sqrt().mean(1)
            return one-.5*two
        row["energy"]=energy_score(post.flatten(2),low.flatten(1))
        row["next_energy_joint"]=energy_score(torch.cat([post.flatten(2),future.flatten(2)],-1),
                                             torch.cat([low.flatten(1),future_truth.flatten(1)],-1))
        row["next_energy_unpaired"]=energy_score(torch.cat(
            [post.flatten(2),torch.roll(future.flatten(2),1,dims=1)],-1),
            torch.cat([low.flatten(1),future_truth.flatten(1)],-1))
        values.append(torch.stack(list(row.values()),-1))
        old=z
    rows=pack(values,row,n,(),save_series,next_frame=("next_",))
    for r in rows:
        if not all(r[f"offset{delta}_identifiable"]==1 for delta in (1,4,16) if delta<x.size(-1)):
            raise RuntimeError("empty offset statistic")
    return rows

def prepare_net(folder,index,device):
    protocol=json.loads((folder/"protocol.json").read_text())
    sig=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    lock=json.loads((folder/"locked.json").read_text())
    if lock["sha256"]!=sha(folder/"best.pt") or protocol["index"]!=index:
        raise ValueError("wrong weights or input manifest")
    cp=load(folder/"best.pt")
    if (cp["signature"]!=sig or cp["selection"]!=lock["selection"]
            or cp["epoch"]!=lock["epoch"] or protocol["particles"]!=4):
        raise ValueError("checkpoint provenance")
    net=Engine(protocol["mode"]).to(device)
    net.load_state_dict(cp["net"],strict=True)
    for m in net.modules():
        if isinstance(m,nn.Conv2d):
            m.to(memory_format=torch.channels_last)
    return net.eval(),sig,lock


def pairs(rows,fields):
    rng=np.random.default_rng(19471)
    boot=rng.integers(0,len(rows),size=(3000,len(rows)))
    results={}
    for ref,alt in fields:
        diff=np.array([r[ref]-r[alt] for r in rows])
        a,b=np.quantile(diff[boot].mean(1),(.025,.975))
        results[ref+"-"+alt]=dict(mean=float(diff.mean()),wins=int((diff>0).sum()),
                                   lo=float(a),hi=float(b))
    return results


def final_stats(study,rows):
    if study=="histories":
        metrics=[("prior","local"),("local","center"),("prior","after"),("zero_mse","after"),
                 ("half_mse","after"),("history","seed"),("mean_r90","truth_r90"),
                 ("correction_r90","prediction_r90"),("start_after","end_after")]
    elif study=="law":
        metrics=[("mse_4","mse_128"),("mse_16","mse_128"),("next_mse_4","next_mse_128"),
                 ("next_energy_unpaired","next_energy_joint"),("next_pair_target","next_pair_pred"),
                 ("offset1_target","offset1_pred"),("offset4_target","offset4_pred"),
                 ("offset16_target","offset16_pred")]
    else:
        metrics=[]
        for k in CLOSED:
            if k==4:continue
            metrics.extend([(f"now_{k}","now_4"),(f"late_{k}","late_4"),
                            ("prior_4",f"prior_{k}"),("after_4",f"after_{k}")])
    mean={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!="case"}
    result=dict(mean=mean,differences=pairs(rows,metrics))
    if study=="law":
        result["moment_ratio"]={k:mean[k+"_tr_product"]/max(mean[k+"_cov_inner"],1.e-30)
                              for k in ("current","future","joint")}
    return result


@torch.no_grad()
def main(out,data,study,source):
    assert study in PROBES
    seed=371147
    device=configure(seed)
    wall=time.monotonic()
    names,lengths,index=cohort(out,data)
    candidates=list(out.parent.glob("*-s[0-9]*-"+str(source)))
    if len(candidates)!=1:
        raise ValueError("need exactly one original training run")
    folder=candidates[0]
    net,signature,lock=prepare_net(folder,index,device)
    task={"histories":histories,"count":outcome,"law":distribution}[study]
    # Bound run memory even for the longest video or reversible detail arm.
    batch={"histories":8,"count":12,"law":4}[study]
    plan=buckets(lengths["val"],0,0,batch)
    config=dict(study=study,source=source,signature=signature,lock=lock,
                batch=batch,index=index,seed=seed,ensemble=list(CLOSED if study=="count" else FIXED)
                if study!="histories" else [4],variant=net.flow.variant,
                main_git=(out/"revision.txt").read_text().strip())
    kwargs={}
    if study=="histories":
        source_dirs=sorted(out.parent.glob("spectrum-*/complete.json"))
        if not source_dirs: raise ValueError("missing training reference")
        basis=source_dirs[0].parent
        signature=json.loads((out/"lengths.json").read_text())["split"]
        kwargs["axes"]=reference_angles(basis,signature)
        config.update(motion_basis=basis.name,axis_sha256=sha(basis/"basis.npz"),
                      local_weights=net.flow.kernel[:,0,0].detach().cpu().tolist())
    log("DIAGNOSTIC",gpu=torch.cuda.get_device_name(),**config)
    stamp=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    lengths_val=lengths["val"]
    example=int(np.argsort(lengths_val,kind="stable")[len(lengths_val)//2])
    records=[]
    cursor=0
    bank=HistorySpectrum() if study=="histories" else None
    if bank is not None:kwargs["bank"]=bank
    file=out/("cursor.npz" if bank is not None else "cursor.json")
    if file.is_file():
        item=bank.restore(file) if bank is not None else json.loads(file.read_text())
        if item["stamp"]!=stamp:
            raise ValueError("interrupted study has a different protocol")
        records=item["records"]
        cursor=item["next"]
    for i,x,ns,total in stream(data,"val",names,lengths,plan,cursor,device,batch=batch,span=1):
        rng=torch.Generator(device=device).manual_seed(seed+i)
        if bank is not None:bank.indices=plan[i]
        batch_rows=task(net,x[1:-1],ns,rng,example in plan[i],**kwargs)
        if sum(r["frames"] for r in batch_rows)!=total:
            raise ValueError("incomplete acquisition")
        for j,r in zip(plan[i],batch_rows,strict=True):
            series=r.pop("series",None)
            if j==example:
                write_rows(out/"trajectory.csv",[dict(frame=t,**{k:a[t] for k,a in series.items()})
                                                for t in range(r["frames"])])
            records.append(dict(case=j,**r))
        if i%5==0 or i+1==len(plan):
            progress=dict(stamp=stamp,records=records,next=i+1)
            if bank is not None:bank.save(file,progress)
            else:write_json(file,progress)
            log("ACCRUED",videos=len(records),seconds=round(time.monotonic()-wall,2),
                peak_gb=round(torch.cuda.max_memory_allocated()/2**30,3))
    records.sort(key=lambda x:x["case"])
    if ([r["case"] for r in records]!=list(range(len(names["val"])))
            or [r["frames"] for r in records]!=lengths_val):
        raise ValueError("fold mismatch")
    result=final_stats(study,records)
    if bank is not None:
        result["angular"]=bank.finish(len(records))
        reference=json.loads((basis/"spectrum.json").read_text())["profile"]
        truth=next(z for z in reference if z["object"]=="truth_warm")
        # The raw sequence is shared. GPU arithmetic may alter trailing digits only.
        np.testing.assert_allclose(result["angular"]["truth"]["general8"],
                                   truth["general8"],rtol=1.e-4,atol=1.e-5)
    result.update(config=config,example=example,cases=len(records),frames=sum(lengths_val))
    write_rows(out/"cases.csv",records)
    write_json(out/"result.json",result)
    done=dict(stamp=stamp,case_count=len(records),frames=sum(lengths_val),
              result_sha=sha(out/"result.json"),job=os.environ["SLURM_JOB_ID"],
              invocation_s=time.monotonic()-wall)
    write_json(out/"complete.json",done)
    log("STUDY_OK",**done)


if __name__=="__main__":
    with torch.cuda.stream(torch.cuda.Stream(device="cuda:0")):
        main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
