"""Paired intervention on a locked policy's last measurement, never on its history."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .field_data import buckets, cohort, log, sha, stream
from .field_mechanism import write_json, write_rows
from .field_model import Field, masked
from .field_response import field_noise, idx, prepare_net
from .field_train import configure
from .rb_dual import State
from .rb_model import ld

SEED=73419
ARMS=('policy','next','random','base')
BATCH=12
POINTS=12
DRAWS=32


def times(n):
    # All eligible short-clip times, otherwise 12 evenly spread physical instants.
    return np.unique(np.linspace(2,n-1,min(n-2,POINTS)).round().astype(int))


def mean(z,m):
    return (z.mean(-2)*m).sum(-1)/m.sum(-1).clamp_min(1)


def ssim(x,y):
    # Gaussian SSIM, valid centres, population covariance, range 2.
    t=torch.arange(-5,6,device=x.device,dtype=x.dtype)
    g=(-t.square()/4.5).softmax(0)
    a=torch.cat([x,y,x*x,y*y,x*y])[:,None]
    v=F.conv2d(F.conv2d(a,g[None,None,None,:]),g[None,None,:,None])
    u,w,xx,yy,xy=v.chunk(5)
    return (((2*u*w+.0004)*(2*(xy-u*w)+.0036))/
            ((u*u+w*w+.0004)*(xx+yy-u*u-w*w+.0036))).mean((1,2,3))


def quality(x,y,m):
    diff=y-x
    return dict(db=10*torch.log10(4/diff.square().mean((1,2)).clamp_min(1.e-12)),
                ssim=ssim(x,y),mae=diff.abs().mean((1,2)),miss=mean(diff.abs(),~m),
                projection=(diff.abs()*m[:,None]).amax((1,2)))


def choose(mask,score,rng):
    # Use the actual top-14 set, even if a score tie straddles rank 14.
    a=score.masked_fill(~mask,torch.inf).argmin(1)
    b=score.masked_fill(mask,-torch.inf).argmax(1)
    base=mask.scatter(1,a[:,None],False)
    r=torch.rand(score.shape,device=score.device,generator=rng)
    c=r.masked_fill(mask.scatter(1,b[:,None],True),-1.).argmax(1)
    lines=torch.stack((a,b,c),1)
    alt=base[:,None].expand(-1,3,-1).scatter(2,lines[:,:,None],True)
    return torch.cat((alt,base[:,None]),1),lines


def take(t,ix):
    return type(t)(*(v[ix] for v in t))


def expand(t):
    return type(t)(*(v.repeat_interleave(4,0) for v in t))


def score(x,y):
    # Finite empirical CRPS at each coordinate.
    k=x.size(2)
    a=(2*torch.arange(k,device=x.device)+1-k)/k
    return ((x-y[:,:,None]).abs()-x.sort(2).values*a[None,None,:,None,None]).mean(2)


def risks(z,c,y,stochastic):
    mu=z.mean(2)
    q=z[:,:,:4].mean(2)
    variance=z.var(2,unbiased=True)
    e=c-y
    bias=mu-c
    # E[(mu_M-c)^2] correction only for conditionally iid samples.
    mc=variance/z.size(2) if stochastic else torch.zeros_like(c)
    out=dict(center=e.square(),four=(q-y).square(),many=(mu-y).square(),
             trace4=variance/4,offset=bias.square()-mc,interaction=2*bias*e,
             sampling=mc*(z.size(2)/4),conditional=(mu-y).square()-mc)
    out['remainder']=out['four']-out['center']-out['sampling']-out['offset']-out['interaction']
    return out


def branch(net,old,mem,x,prev,m,score0,e,picks,other):
    # Nothing from x or prev enters the choice. All three alternatives are
    # discarded after scoring and share the deployed random numbers.
    masks,lines=choose(m,score0,other)
    common=~masks.any(1)
    late_common=common & ~mem.mask
    b=len(x)
    old4,mem4=expand(old),expand(mem)
    def rep(v):return v.repeat_interleave(4,0)
    def un(v):return v.unflatten(0,(b,4))
    flat=masks.flatten(0,1)
    obs=masked(rep(x),flat)
    stochastic=net.flow.variant not in ('direct','empirical')
    deployed=(e,picks)
    if stochastic:
        u,more=field_noise(x,b,net.flow.d,DRAWS-4,other)
        e=torch.cat([e,more],1)
        picks=torch.cat([picks,idx(u,4)],1)
    state,ctx=net.flow(obs,flat,old4,rep(e),rep(picks))
    z=un(state.post[:,:,0])
    q=z[:,:,:4]
    center=un(ctx[2][:,0,0])
    low=ld(x)[:,0]
    prior=old.forecast[:,:,0].mean(1)
    pred_sd=old.forecast[:,:,0].std(1)
    cols=torch.arange(112,device=x.device)
    dist=(cols-lines[:,:,None]).abs()
    current,late,pred,_=net.reader(obs,flat,q.flatten(0,1),mem4,True)
    img,back=un(current.image),un(late)
    fore=un(pred)[:,0]
    mu=z.mean(2)
    qbar=q.mean(2)
    # Change the centre only. Re-use the actual four-member deviations.
    def render(v):
        r,l,*_=net.reader(obs,flat,v.flatten(0,1),mem4,True)
        return un(r.image),un(l)
    rec,lrec=render(q-qbar[:,:,None]+center[:,:,None])
    # Swap the other equal-budget branch's dispersion only where all are hidden.
    other_arm=[1,0,0,0]
    dev=q-qbar[:,:,None]
    swapped=torch.where(common[:,None,None,None],dev[:,other_arm],dev)
    swap,lswap=render(qbar[:,:,None]+swapped)
    y=low[:,None]
    out={}
    def add(key,val,region=common):
        out[key]=mean(val,region[:,None])
    def paired(key,val,region=common):
        out[key]=mean(val,region)
    def err(key,v,truth,region=common):
        diff=v-truth[:,None]
        add(key,diff.square(),region)
        add(key+'_mae',diff.abs(),region)
    for key,v in risks(z,center,y,stochastic).items():add(key,v)
    err('read',img,x)
    err('delay',back,prev,late_common)
    err('ctr_read',rec,x)
    err('ctr_delay',lrec,prev,late_common)
    err('sd_swap',swap,x)
    err('sd_swap_delay',lswap,prev,late_common)
    add('read_low',(ld(img.flatten(0,1))[:,0].reshape_as(center)-y).square())
    add('read_change',(img-fore[:,None]).square())
    add('center_change',(center-prior[:,None]).square())
    add('late_change',(back-mem.image[:,None]).square(),late_common)
    add('marginal_read',(img-img[:,3:]).square())
    add('marginal_center',(center-center[:,3:]).square())
    add('marginal_spread',(z.std(2)-z[:,3:].std(2)).square())
    add('read_pre',(fore[:,None]-x[:,None]).square())
    add('late_pre',(mem.image[:,None]-prev[:,None]).square(),late_common)
    add('pre',(prior[:,None]-y).square())
    add('full',(img-x[:,None]).square(),torch.ones_like(common))
    out['hidden_mae']=mean((img-x[:,None]).abs(),~masks)
    out['now_db']=10*torch.log10(4/out['full'].clamp_min(1.e-12))
    out['late_db']=10*torch.log10(4/(back-prev[:,None]).square().mean((-1,-2)).clamp_min(1.e-12))
    out['now_ssim']=un(ssim(rep(x),current.image))
    out['late_ssim']=un(ssim(rep(prev),late))
    out['project']=(img-x[:,None]).abs().masked_fill(~masks[:,:,None],0).amax((-2,-1))
    out['project_prev']=(back-prev[:,None]).abs().masked_fill(~mem.mask[:,None,None],0).amax((-2,-1))
    # Keep the mean exactly fixed when changing the residual distribution.
    add('crps',score(z,y))
    transferred=mu[:,:,None]+(z-mu[:,:,None])[:,other_arm]
    add('other_shape',score(transferred,y))
    # Out-of-sample second-moment response beyond the learned conditional centre.
    # Compare two squared-residual forecasts under matched half-sample noise.
    var=z.var(2)
    target=(center-y).square()
    add('var_loss',(var-target).square())
    add('var_swap_loss',(var[:,other_arm]-target).square())
    add('var_shift',(var-var[:,other_arm]).square())
    if stochastic:
        left,right=z.chunk(2,2)
        def diff(t):return t-t[:,other_arm]
        add('replicated_shift',diff(left.var(2))*diff(right.var(2)))
        add('replicated_mean',diff(left.mean(2))*diff(right.mean(2)))
    for name,v,target0,region in [('image',img,x,common),('center',center,low,common),
                                  ('delay',back,prev,late_common)]:
        delta=v[:,0]-v[:,1]
        paired(name+'_move',delta.square(),region)
        paired(name+'_align',2*(target0-v[:,1])*delta,region)
        paired(name+'_gain',(v[:,1]-target0).square()-(v[:,0]-target0).square(),region)
    # Full-frame error factors into the contested two columns plus the complement.
    alt=~(masks[:,0]|masks[:,1])
    contested=masks[:,0]^masks[:,1]
    gain=(img[:,1]-x).square()-(img[:,0]-x).square()
    paired('duel_hidden',gain,alt)
    paired('duel_A_self',gain,masks[:,0]&~masks[:,1])
    paired('duel_B_self',gain,masks[:,1]&~masks[:,0])
    paired('duel_self',gain,contested)
    paired('duel_total',gain,torch.ones_like(common))
    out['lines']=lines.float()
    out['score']=score0.gather(1,lines)
    out['age']=old.age.gather(1,lines)
    out['innovation']=(low-prior).square().mean(1).gather(1,lines)
    out['disagreement']=pred_sd.square().mean(1).gather(1,lines)
    out['self']=(img[:,3]-x).square().mean(1).gather(1,lines)
    out['common_n']=common.sum(1)
    out['read_bias']=mean((ld(img.flatten(0,1))[:,0].reshape_as(center)-center).square(),common[:,None])
    out['replicate_cost']=mean((qbar-mu).square(),common[:,None])
    out['own_shift']=mean((var-var[:,other_arm]).abs(),common[:,None])
    out['late_n']=late_common.sum(1)
    # Spatial summaries of the diagnostic 14-minus-13 change. Keep sums and counts.
    d=img[:,:3]-img[:,3:]
    dc=center[:,:3]-center[:,3:]
    dy=back[:,:3]-back[:,3:]
    maps=dict(move=d.square().mean(2),gain=((img[:,3:]-x[:,None]).square()-
              (img[:,:3]-x[:,None]).square()).mean(2),center=dc.square().mean(2),
              delay=((back[:,3:]-prev[:,None]).square()-(back[:,:3]-prev[:,None]).square()).mean(2),
              shift=(var[:,:3]-var[:,3:]).mean(2),late_move=dy.square().mean(2),
              center_gain=((center[:,3:]-y).square()-(center[:,:3]-y).square()).mean(2))
    bins=[dist==1,dist==2,(dist>=3)&(dist<=4),(dist>=5)&(dist<=8),dist>=9]
    bins.extend([old.age[:,None]==0,(old.age[:,None]>=1)&(old.age[:,None]<=3),
                 (old.age[:,None]>=4)&(old.age[:,None]<32),old.age[:,None]>=32])
    region=torch.stack([r.expand_as(dist) for r in bins],2)
    for late_flag,mask in enumerate([common,late_common]):
        sel=(region & mask[:,None,None]).float()
        out['count'+str(late_flag)]=sel.sum(-1)
        for key,v in maps.items():
            if (key in ('delay','late_move'))==bool(late_flag):
                out['spatial_'+key]=(v[:,:,None]*sel).sum(-1)
    traces=dict(mask=m,hidden=common,past_hidden=late_common,age=old.age,
        innovation=(low-prior).square().mean(1),sd=pred_sd.square().mean(1),
        choice=lines,ab_gain=gain.mean(1),ab_move=(img[:,0]-img[:,1]).square().mean(1),
        **{k:v[:,0] for k,v in maps.items()})
    rect,rt=rectangle(net,old,mem,x,prev,m,score0,lines,*deployed,img,back)
    out.update(rect)
    traces.update(rect_now=rt['now'],rect_late=rt['late'],j=rect['rect_j'])
    return out,traces,img[:,0],back[:,0]


def cov_features(a,b):
    """[batch, four draws, depth]. Retain negative unbiased estimates."""
    x=a-a.mean(1,keepdim=True)
    y=b-b.mean(1,keepdim=True)
    plug=((x*y).sum(1)/3).square()
    prod=(x.square().sum(1)/3)*(y.square().sum(1)/3)
    def u(z):
        a,b,c,d=z.unbind(1)
        return torch.stack(((a-b)*(c-d),(a-c)*(b-d),(a-d)*(b-c)),1)
    pair=(u(x)*u(y)).sum(1)/12
    return torch.stack((pair,plug,prod),1).mean(-1)


def rectangle(net,old,mem,x,prev,m,scores,lines,eps,picks,img,back):
    # Row switch rank 14 <-> 15. Column switch rank 13 <-> random outsider.
    i,ip,jp=lines.T
    keep=m.scatter(1,i[:,None],False)
    j=scores.masked_fill(~keep,torch.inf).argmin(1)
    base=keep.scatter(1,j[:,None],False)
    new=base.scatter(1,jp[:,None],True)
    extra=new[:,None].expand(-1,2,-1).scatter(2,lines[:,:2,None],True)
    def twice(v):return v.repeat_interleave(2,0)
    def repeat(t):return type(t)(*(twice(v) for v in t))
    flat=extra.flatten(0,1)
    _,r,l,_,_=net.receive(masked(twice(x),flat),flat,repeat(old),repeat(mem),
                           twice(eps),twice(picks),True)
    both=m|extra.any(1)
    hidden=~both
    free=hidden & ~mem.mask
    rows=torch.arange(len(x),device=x.device)
    forecast=old.forecast[:,:,0]
    dev=forecast-forecast.mean(1,keepdim=True)
    def vec(v):return dev.permute(0,3,1,2)[rows,v].flatten(1)
    def corr(a,b):return F.cosine_similarity(vec(a),vec(b),dim=1).abs()
    def close(a,b):return 1./(1+(a-b).abs())
    def cross(f):return f(i,j)+f(ip,jp)-f(i,jp)-f(ip,j)
    out=dict(rect_j=j.float(),rect_geometry=cross(close),rect_corr=cross(corr),
             rect_budget=extra.sum(2).float(),rect_n=hidden.sum(1),
             rect_projection=(r.image-twice(x)).abs().masked_fill(~flat[:,None],0).amax((1,2)).reshape(-1,2))
    ordered=forecast.permute(0,3,1,2)
    def cov(a,b):return cov_features(ordered[rows,a],ordered[rows,b])
    four=torch.stack([cov(i,j),cov(ip,j),cov(i,jp),cov(ip,jp)],1)
    for k,key in enumerate(['u','plug','product']):
        values=four[:,:,k]
        out['rect_'+key]=values[:,0]+values[:,3]-values[:,1]-values[:,2]
        out['raw_'+key]=values
    trace={}
    for name,target,region,first,second in [('now',x,hidden,img,r.image),('late',prev,free,back,l)]:
        images=torch.cat((first[:,:2],second.unflatten(0,(len(x),2))),1)
        # order (i,j), (ip,j), (i,jp), (ip,jp)
        loss=(images-target[:,None]).square()
        trace[name]=(loss[:,0]+loss[:,3]-loss[:,1]-loss[:,2]).mean(1)
        for scope,h in [('all',torch.ones_like(hidden)),('hidden',region)]:
            key='rect_'+name+'_'+scope
            values=mean(loss,h[:,None])
            a,b,c,d=values.T
            u,v=a-b,c-d
            out[key]=u-v
            out[key+'_abs']=(u-v).abs()
            out[key+'_flip']=(u*v<0).float()
            out[key+'_regret']=torch.where(u*v<0,v.abs(),0.)
            out[key+'_u']=u
            out[key+'_v']=v
            out[key+'_scale']=.5*(u.abs()+v.abs())
            out[key+'_loss']=values
            for group in ['geometry','corr','u','plug','product']:
                g=out['rect_'+group].sign()
                out[key+'_'+group]=g*(u-v)
    return out,trace


def collect(net,x,ns,ids,seed,example=-1):
    """One natural roll-out. Snapshot selected histories before the real update."""
    rng=torch.Generator(device=x.device).manual_seed(seed)
    other=torch.Generator(device=x.device).manual_seed(seed+100000)
    b=x.shape[1]
    schedule={}
    for j,(video,n) in enumerate(zip(ids,ns,strict=True)):
        for t in (range(2,n) if video==example else times(n)):
            schedule.setdefault(int(t),[]).append(j)
    snapshots=[]
    fields=[]
    timeline=[]
    old=mem=None
    for t,truth in enumerate(x):
        if not t:
            m=net.policy.cold_mask.expand(b,-1)
        else:
            m,scores=net.policy.choose(old)
        u,e=field_noise(x,b,net.flow.d,4,rng)
        picks=idx(u,4)
        current,r,back,_,ctx=net.receive(masked(truth,m),m,old,mem,e,picks,t>=2)
        if t in schedule:
            js=schedule[t]
            ix=torch.as_tensor(js,device=x.device)
            values=(*old,*mem,truth,x[t-1],m,scores,e,picks,r.image,back)
            snapshots.append(tuple(v.index_select(0,ix) for v in values))
            fields.extend([(ids[j],t) for j in js])
        low=ld(truth)[:,0]
        z=current.post[:,:,0]
        table=dict(center=mean((ctx[2][:,0,0]-low).square(),~m),
                   four=mean((z.mean(1)-low).square(),~m),trace4=mean(z.var(1)/4,~m),
                   coverage=m.float(),budget=m.sum(1).float())
        if t>=2:quality_cache=quality(x[t-1],back,mem.mask)
        for k,v in quality(truth,r.image,m).items():
            table['now_'+k]=v
            table['late_'+k]=v if t<2 else quality_cache[k]
        timeline.append(table)
        old,mem=current,r
    history={k:torch.stack([v[k] for v in timeline]).cpu().numpy() for k in timeline[0]}
    records=[]
    for j,(v,n) in enumerate(zip(ids,ns,strict=True)):
        row=dict(case=v,frames=n)
        for k,y in history.items():
            arr=y[:n,j]
            if k=='coverage':
                row['coverage']=float(arr.any(0).mean())
                row['repeat']=float((arr[1:]*arr[:-1]).sum(1).mean()/14)
            elif k=='budget':
                assert np.all(arr==14)
            elif k in ('center','four','trace4'):
                row[k]=float(arr[1:].mean())
            elif k.startswith('late_'):
                # First and terminal targets retain immediate readout.
                row[k]=float((arr[2:].sum()+history['now_'+k[5:]][0,j]+history['now_'+k[5:]][n-1,j])/n)
            else:row[k]=float(arr.mean())
        assert row['now_projection']==row['late_projection']==0
        records.append(row)
    out={}
    traces={}
    bank=[torch.cat(v) for v in zip(*snapshots)]
    cuts=len(Field._fields)
    end=cuts+len(State._fields)
    for start in range(0,len(fields),6):
        data=[a[start:start+6] for a in bank]
        old,mem=Field(*data[:cuts]),State(*data[cuts:end])
        tab,trace,a,l=branch(net,old,mem,*data[end:-2],other)
        tab['replay']=(a-data[-2]).abs().amax((1,2))
        tab['replay_late']=(l-data[-1]).abs().amax((1,2))
        for k,u in tab.items():out.setdefault(k,[]).append(u)
        for k,u in trace.items():traces.setdefault(k,[]).append(u)
    vids,ticks=np.asarray(fields).T
    arrays={k:torch.cat(v).cpu().numpy() for k,v in out.items()}
    arrays.update(video=vids,t=ticks)
    if not all(np.isfinite(a).all() for a in arrays.values()):raise ArithmeticError('nonfinite statistic')
    if max(arrays[k].max() for k in ('replay','replay_late'))>2.e-4:
        raise ValueError(('main path drift',arrays['replay'].max(),arrays['replay_late'].max()))
    assert np.all(arrays['common_n']==96) and np.all(arrays['rect_n']==96)
    assert np.all(arrays['rect_budget']==14) and not arrays['rect_projection'].any()
    assert arrays['project'].max()==arrays['project_prev'].max()==0
    np.testing.assert_allclose(arrays['duel_total'],(98-1)/112*arrays['duel_hidden']+
                               2/112*arrays['duel_self'],atol=1.e-7)
    for name in ['image','center','delay']:
        np.testing.assert_allclose(arrays[name+'_gain'],arrays[name+'_align']-arrays[name+'_move'],atol=2.e-7)
    extra={}
    if example in ids:
        mask=vids==example
        extra={k:torch.cat(v).cpu().numpy()[mask] for k,v in traces.items()}
        extra['frame']=ticks[mask]
        extra['reference']=x[2:ns[ids.index(example)],ids.index(example),:,56].cpu().numpy()
    keep=np.array([t in times(ns[ids.index(v)]) for v,t in fields])
    return records,{k:a[keep] for k,a in arrays.items()},extra


def intervals(rows):
    rng=np.random.default_rng(SEED)
    ix=rng.integers(0,len(rows),(3000,len(rows)))
    result={}
    for key in rows[0]:
        if key=='case':continue
        v=np.asarray([r[key] for r in rows],dtype=float)
        result[key]=[float(v.mean()),*np.quantile(v[ix].mean(1),[.025,.975]).tolist(),int((v>0).sum())]
    return result


def summarize(records,tab):
    ids=tab['video']
    by={r['case']:r for r in records}
    def avg(v):return np.bincount(ids,weights=v)/np.bincount(ids)
    def add(key,v):
        for i,x in enumerate(avg(v)):by[i][key]=float(x)
    for k,v in tab.items():
        if k.startswith('raw_') or k in ('video','t','lines','rect_budget','rect_projection') or v.ndim>2 or k.endswith('_loss') and k.startswith('rect_'):continue
        if v.ndim==1:add(k,v)
        elif v.shape[1]==1:add(k,v[:,0])
        else:
            for j in range(v.shape[1]):add(k+'_'+ARMS[j],v[:,j])
    for k in ['read','delay','center','four','many','crps','read_mae','delay_mae','hidden_mae',
              'full','now_db','late_db','now_ssim','late_ssim','marginal_read','marginal_center']:
        for j in [1,2,3]:
            sign=1 if k.endswith(('_db','_ssim')) else -1
            add(k+'_over_'+ARMS[j],sign*(tab[k][:,0]-tab[k][:,j]))
    for k,l in [('ctr_read','read'),('ctr_delay','delay'),('sd_swap','read'),
                ('sd_swap_delay','delay'),('other_shape','crps'),('var_swap_loss','var_loss')]:
        gain=tab[k]-tab[l]
        add(k+'_cost',gain[:,0])
        add(k+'_symmetric',gain[:,:2].mean(1))
    for k,l in [('pre','center'),('read_pre','read'),('late_pre','delay')]:
        add(l+'_improvement',tab[k][:,0]-tab[l][:,0])
    add('repeat_gap',tab['four'][:,0]-tab['center'][:,0]-tab['sampling'][:,0])
    add('inf_gap',tab['conditional'][:,0]-tab['center'][:,0])
    add('bad_update',tab['read'][:,0]>tab['read'][:,3])
    add('large_bad',((tab['marginal_read'][:,0]>tab['marginal_read'][:,1])&
                     (tab['read'][:,0]>tab['read'][:,1])).astype(float))
    add('center_to_reader',tab['center'][:,0]-tab['read_low'][:,0])
    add('center_to_reader_pair',tab['image_gain']-tab['center_gain'])
    add('shape_over_other',tab['other_shape'][:,0]-tab['crps'][:,0])
    add('movement_product',tab['image_move']*tab['image_gain'])
    add('larger',tab['marginal_read'][:,0]>tab['marginal_read'][:,1])
    for row in records:
        row['gap']=row['four']-row['center']
        row['extra']=row['gap']-row['trace4']
    for name in ['image','center','delay']:
        for key in ['gain','move']:
            value=tab[name+'_'+key]
            add(name+'_'+key+'_sq',value**2)
    # Per-video weighting of time/candidate observations; spatial bins
    # additionally weighted by the number of eligible hidden columns.
    w=1/np.bincount(ids)[ids]
    spatial={}
    for key,data in tab.items():
        if not key.startswith('spatial_'):continue
        n=tab['count'+str(int(key in ('spatial_delay','spatial_late_move')))]
        num=(w[:,None,None]*data).sum(0)
        den=(w[:,None,None]*n).sum(0)
        spatial[key]=dict(mean=(num/np.maximum(den,1.e-12)).tolist(),weight=den.tolist())
    # Explanatory summaries only. Rank within each decision's real candidates.
    relation={}
    for k in ('innovation','disagreement','score','age','marginal_read','marginal_center','marginal_spread'):
        v=tab[k][:,:3]
        for label,y in [('move',tab['marginal_read'][:,:3]),('gain',tab['read'][:,3:]-tab['read'][:,:3]),
                        ('delayed',tab['delay'][:,3:]-tab['delay'][:,:3]),
                        ('self',tab['self']),('center',tab['center'][:,3:]-tab['center'][:,:3])]:
            x=v-v.mean(1,keepdims=True)
            a=y-y.mean(1,keepdims=True)
            corr=(w[:,None]*x*a).sum()/np.sqrt(max(1.e-30,(w[:,None]*x*x).sum()*(w[:,None]*a*a).sum()))
            relation[k+'_'+label]=float(corr)
            if label=='gain':add(k+'_cov',np.mean(x*a,axis=1))
    for key,val in [('move_gain',('image_move','image_gain')),
                    ('center_read',('center_gain','image_gain')),
                    ('delay_read',('delay_gain','image_gain'))]:
        x,y=[tab[k] for k in val]
        u=x-np.average(x,weights=w)
        v=y-np.average(y,weights=w)
        relation[key]=float(np.sum(w*u*v)/max(1.e-25,np.sqrt(np.sum(w*u*u)*np.sum(w*v*v))))
    groups={}
    for k in ['geometry','corr','u','plug','product']:
        v=tab['rect_'+k]
        for sign in [-1,0,1]:
            take=np.sign(v)==sign
            if not take.any():continue
            counts=np.bincount(ids[take],minlength=len(records))
            rows=[]
            for i in np.flatnonzero(counts):
                sub=(ids==i)&take
                rows.append({a:float(u[sub].mean()) for a,u in tab.items()
                    if a.startswith(('rect_now','rect_late')) and u.ndim==1 and
                    (a.endswith('hidden') or a.endswith('all') or a.endswith('flip'))})
            groups[k+str(sign)]=dict(videos=len(rows),events=int(take.sum()),values=intervals(rows))
    # Diagnostic partial correlations. No learned score is returned to the policy.
    features=['geometry','product','plug','u','corr']
    raw_w=np.repeat(w,4)
    def co(x,y,v):
        x=x.astype(float)-np.average(x,weights=v)
        y=y.astype(float)-np.average(y,weights=v)
        return float((v*x*y).sum()/max(1.e-40,np.sqrt((v*x*x).sum()*(v*y*y).sum())))
    raw={k:tab['raw_'+k].flatten() for k in ['u','plug','product']}
    cov_report=dict(raw_u_plug=co(raw['u'],raw['plug'],raw_w),
                    raw_u_product=co(raw['u'],raw['product'],raw_w),
                    negative=float(np.average(raw['u']<0,weights=raw_w)),
                    raw_mean={k:float(np.average(v,weights=raw_w)) for k,v in raw.items()},
                    rect_u_plug=co(tab['rect_u'],tab['rect_plug'],w))
    cov_report['targets']={}
    for target in ['now_all','now_hidden','late_all','late_hidden']:
        y=tab['rect_'+target].astype(float)
        result={}
        for key in features:
            x=tab['rect_'+key].astype(float)
            controls=[v for v in ['geometry','product','plug'] if v!=key]
            matrix=np.column_stack([np.ones_like(x),*[tab['rect_'+k] for k in controls]])
            wt=np.sqrt(w)
            def residual(z):
                coef=np.linalg.lstsq(matrix*wt[:,None],z*wt,rcond=None)[0]
                return z-matrix@coef
            a,b=residual(x),residual(y)
            result[key]=dict(corr=co(x,y,w),partial=co(a,b,w),controls=controls)
            add('partial_'+target+'_'+key,a*b)
        cov_report['targets'][target]=result
    windows={}
    length=np.array([r['frames'] for r in records])
    stage=np.minimum(2,(tab['t']-2)*3//(length[ids]-2))
    for p in range(3):
        keep=stage==p
        unique=np.unique(ids[keep])
        rows=[]
        for i in unique:
            sel=(ids==i)&keep
            rows.append({a:float(tab[a][sel].mean()) for a in
                ['image_gain','delay_gain','image_move','center_gain','rect_now_hidden','rect_now_hidden_flip']})
        windows[str(p)]=dict(videos=len(rows),events=int(keep.sum()),values=intervals(rows))
    return dict(intervals=intervals(records),spatial=spatial,within=relation,groups=groups,windows=windows,covariance=cov_report)


def atomic(path,**data):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    os.replace(tmp,path)


def compact(out,report,records,extra):
    keys=['case','frames','four','center','trace4','inf_gap','sampling_policy','offset_policy',
          'interaction_policy','image_gain','delay_gain','read_over_random','ctr_read_cost',
          'sd_swap_symmetric','other_shape_symmetric','rect_now_hidden','rect_late_hidden',
          'rect_now_hidden_geometry','rect_now_hidden_flip','rect_now_hidden_abs']
    data=np.array([[r[k] for k in keys] for r in records],dtype='f')
    def slim(d):
        if isinstance(d,dict):return {k:slim(v) for k,v in d.items()}
        if isinstance(d,list):return list(map(slim,d))
        if isinstance(d,float):return float('%.7g'%d)
        return d
    # Display-only quantization and angular pooling of the anonymous time map.
    payload=dict(report=json.dumps(slim(report),separators=(',',':')),keys=keys,rows=data,
                 frame=extra['frame'],choice=extra['choice'],j=extra['j'],mask=extra['mask'],
                 hidden=extra['hidden'],past_hidden=extra['past_hidden'],
                 reference=np.rint((extra['reference']+1)*127.5).clip(0,255).astype('u1'))
    for name in ['ab_gain','ab_move','rect_now','rect_late','gain','move','delay','center_gain','shift','innovation']:
        ok=extra['past_hidden'] if name in ['delay','rect_late'] else extra['hidden']
        if name=='innovation':ok=extra['mask']
        v=extra[name]
        scale=max(float(abs(v[ok]).max()),1.e-12)
        payload[name]=np.rint(np.sign(v)*np.sqrt(abs(v)/scale)*126).clip(-126,126).astype('int8')
        payload[name][~ok]=-128
        payload[name+'_scale']=scale
    atomic(out/'portable.npz',**payload)


@torch.inference_mode()
def run(out,data,folder):
    device=configure(SEED)
    start=time.monotonic()
    names,lengths,index=cohort(out,data)
    net,signature,lock=prepare_net(folder,index,device)
    proto=json.loads((folder/'protocol.json').read_text())
    if (proto['cold'],proto['warm'],proto['particles'],proto['seed'])!=(4,2,4,811):
        raise ValueError('not the frozen reference')
    ns=lengths['val']
    example=int(np.argsort(ns,kind='stable')[len(ns)//2])
    config=dict(revision=(out/'revision').read_text().strip(),source=folder.name,
                source_git=proto['revision'],variant=net.flow.variant,signature=signature,
                lock=lock,index=index,seed=SEED,example=example,points=POINTS,batch=BATCH,
                draws=4 if net.flow.variant in ('direct','empirical') else DRAWS)
    stamp=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    log('BEGIN_EVIDENCE',**config)
    plan=buckets(ns,0,0,BATCH)
    cursor=0
    records=[]
    tables=[]
    cards=[]
    for i in range(len(plan)):
        file=out/f'batch-{i:03}.npz'
        if not file.exists():break
        with np.load(file) as f:
            if str(f['stamp'])!=stamp:raise ValueError('resume mismatch')
            rows=json.loads(str(f['rows']))
            if [r['case'] for r in rows]!=plan[i]:raise ValueError('order')
            records.extend(rows)
            cards.append(str(f['card']))
            tables.append({k:f[k] for k in f.files if k not in ('rows','stamp','card')})
            cursor+=1
    card=torch.cuda.get_device_name()
    for i,x,_,total in stream(data,'val',names,lengths,plan,cursor,device,batch=BATCH,span=1):
        ids=plan[i]
        rows,tab,example_data=collect(net,x[1:-1],[ns[j] for j in ids],ids,SEED+i,example)
        if sum(r['frames'] for r in rows)!=total:raise ValueError('clip coverage')
        if example_data:atomic(out/'example.npz',**example_data)
        atomic(out/f'batch-{i:03}.npz',stamp=stamp,card=card,rows=json.dumps(rows),**tab)
        records.extend(rows)
        tables.append(tab)
        cards.append(card)
        log('BATCH',batch=i,videos=len(records),seconds=round(time.monotonic()-start,2),
            peak_gb=round(torch.cuda.max_memory_allocated()/2**30,3))
    records.sort(key=lambda r:r['case'])
    if [r['case'] for r in records]!=list(range(500)) or [r['frames'] for r in records]!=ns:
        raise ValueError('incomplete validation')
    all_data={k:np.concatenate([t[k] for t in tables]) for k in tables[0]}
    for j,n in enumerate(ns):
        np.testing.assert_array_equal(all_data['t'][all_data['video']==j],times(n))
    atomic(out/'events.npz',**all_data)
    report=summarize(records,all_data)
    report.update(config=config,videos=len(records),frames=sum(ns),events=len(all_data['t']),
                  cards=sorted(set(cards)),seconds=time.monotonic()-start)
    write_rows(out/'cases.csv',records)
    write_json(out/'summary.json',report)
    with np.load(out/'example.npz') as f:compact(out,report,records,f)
    p=out/'portable.npz'
    receipt=dict(job=os.environ['SLURM_JOB_ID'],bytes=p.stat().st_size,sha256=sha(p),
                 events=report['events'],videos=len(records),seconds=time.monotonic()-start)
    write_json(out/'complete.json',receipt)
    log('EVIDENCE_OK',**receipt)


if __name__=='__main__':
    run(Path.cwd(),Path(sys.argv[1]),Path(sys.argv[2]))
