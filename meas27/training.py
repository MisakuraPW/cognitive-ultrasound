"""Sequence-preserving training and locked replay for the raw measurement experiments."""
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from .adapter import ld, line_signal, selected

SPAN=8
BATCH=4
SEED=811

def partition(rows,subject):
    z={n:[] for n in ('train','val','test')}
    if subject is None:
        for i in rows:z[i['split']].append(i)
    else:
        letters='abcdef'
        validation=letters[(letters.index(subject)+1)%6]
        for i in rows:z['test' if i['group']==subject else 'val' if i['group']==validation else 'train'].append(i)
    ids=[set(i['group'] for i in t) for t in z.values()]
    if not all(ids) or sum(map(len,ids))!=len(set.union(*ids)):raise ValueError('split leaked')
    return z

def batches(rows,epoch):
    rng=np.random.default_rng(SEED+epoch*100)
    data={}
    for r in rng.permutation(rows):
        data.setdefault(r['width'],[]).append(r)
    groups=[rs[k:k+BATCH] for rs in data.values() for k in range(0,len(rs),BATCH)]
    rng.shuffle(groups)
    return groups

def batch_data(path,rs,device):
    if hasattr(path,'batch'):
        return path.batch(rs,device)
    t=max(i['frames'] for i in rs); b=len(rs); h,w=rs[0]['height'],rs[0]['width']
    mr=rs[0]['anchors']>0
    c=max(i['coils'] for i in rs) if mr else 6
    raw=torch.zeros(t,b,c,h,w,dtype=torch.complex64 if mr else torch.float32,device=device)
    y=torch.zeros(t,b,h,w,dtype=torch.float32,device=device)
    for j,r in enumerate(rs):
        key=r['key']; n=r['frames']
        a=torch.from_numpy(np.load(path/(key+'_obs.npy')))
        if 'channels' in r:
            a=a[:,list(r['channels'])]
        v=torch.from_numpy(np.load(path/(key+'_target.npy')))
        if a.shape[0]!=n or a.shape[2:]!=(h,w) or v.shape!=(n,h,w):raise ValueError(key)
        raw[:n,j,:a.shape[1]].copy_(a)
        y[:n,j].copy_(v)
    lens=torch.tensor([r['frames'] for r in rs],device=device)
    return raw,y,lens

def train_batch(net,opt,raw,y,lens,epoch,epochs,ib,nb,steps,amp,warm):
    device=raw.device
    net.configure(raw.shape[-1])
    n,b=y.shape[:2]
    prev=mem=None
    learn=epoch>warm
    totals=torch.zeros(7,device=device)
    # Simulation labels never enter the inference branch, including the gain targets.
    signal=(net.observation(raw.flatten(0,1)) if hasattr(net,'observation')
            else line_signal(raw.flatten(0,1),net.mr))
    truth=ld(signal).reshape(n,b,2,net.spec.bins,net.width)
    for start in range(0,n,SPAN):
        count=min(SPAN,n-start)
        opt.zero_grad(set_to_none=True)
        loss=0.
        with torch.autocast(device_type=device.type,enabled=amp,dtype=torch.bfloat16):
            for t in range(start,start+count):
                eps,ix,tau,rnd,draw=net.noise(b,SEED+100000*epoch+200*ib+t,True)
                mask,score=net.choose(prev,rnd,explore=not learn)
                raw_t=raw[t]
                obs=selected(raw_t,mask)
                live=(t<lens).float()
                nxt=(t+1<lens).float()
                label=torch.stack((truth[t],truth[min(n-1,t+1)]),1)
                belief,s,late,pred,_,ctx=net.receive(obs,mask,prev,mem,eps,ix,t>=2,label,tau,nxt)
                parts=net.flow.losses(belief,ctx,mask,label,nxt,warm=t>0)
                fm=parts[:,0]+parts[:,1]+.1*(parts[:,2]+parts[:,3])
                def mse(u,v):return 4*(u-v).square().mean((1,2))
                if getattr(net,'fixed_reader',False):
                    rec=delay=forecast=live*0.
                else:
                    rec=mse(s.image,y[t])
                    delay=mse(late,y[t-1]) if t>=2 else live*0.
                    forecast=mse(pred,y[t]) if t else live*0.
                head=live*0.
                if learn and t>=2 and (t+epoch+ib)%4==0:
                    ids,reward=net.gain(raw_t,y[t],y[t-1],mask,prev,mem,eps,ix,draw)
                    scores=(net.exchange_logits(score,mask,ids) if hasattr(net,'exchange_logits')
                            else score.gather(1,ids))
                    avg=scores.mean(1,keepdim=True)
                    err=(scores-avg-reward).square().mean(1)+.1*avg[:,0].square()
                    head=2.*err
                elif t>0 and not learn:
                    head=net.policy.supervision(score,ctx[0],truth[t])
                total=fm+rec+delay+.1*forecast+.1*head
                loss=loss+(total*live).sum()
                totals+=torch.stack([q.detach() for q in (total,fm,rec,delay,head,forecast,live)]).mul(live).sum(1)
                prev=belief;mem=s
        (loss/(count*b)).backward()
        g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        frac=(epoch-1+(ib+start/n)/nb)/epochs
        opt.param_groups[0]['lr']=.0006*min(1.,(steps+1)/40)*(.075+.925*.5*(1.+math.cos(math.pi*frac)))
        opt.step();steps+=1
        prev=prev.truncated();mem=mem.stopped()
    return totals,steps

def ssim(a,y):
    d=torch.arange(-5,6,device=y.device,dtype=torch.float32)
    k=(-.5*(d/1.5)**2).exp();k=k/k.sum()
    k=(k[:,None]*k[None,:])[None,None]
    m,n,r,v,c=F.conv2d(torch.cat([a,y,a*a,y*y,a*y])[:,None],k).chunk(5,0)
    z=((2*m*n+.0001)*(2*(c-m*n)+.0009))/((m*m+n*n+.0001)*(r-m*m+v-n*n+.0009))
    return z.mean((1,2,3))

def measures(out,y,full=True):
    x=out.clamp(0,1)
    d=x-y
    r={'psnr':float((-10*d.square().mean((1,2)).clamp_min(1.e-12).log10()).mean())}
    if full:
        r.update(ssim=float(ssim(x,y).mean()),mae=float(d.abs().mean()),
            nrmse=float(torch.sqrt(d.square().sum()/y.square().sum().clamp_min(1e-12))))
    if not np.isfinite(list(r.values())).all():raise ValueError('nonfinite score')
    return r

@torch.no_grad()
def run_sequence(net,x,seed,control=False,delayed=True,timing=False):
    """Public inference API accepts no label arrays. select -> acquire -> receive."""
    net.configure(x.shape[-1])
    previous=memory=None
    images=[];late=[];refs=[];masks=[]
    times=[]
    timed=timing and x.is_cuda
    if timed:
        events=[torch.cuda.Event(enable_timing=True) for _ in range(len(x)*2+1)]
        for e in events:e.record()
        torch.cuda.synchronize()
    begin=time.perf_counter()
    if timed:events[0].record()
    for t,raw in enumerate(x):
        eps,idx,_,rnd,_=net.noise(len(raw),seed+101*t,False)
        m,_=net.choose(previous,rnd,control)
        obs=selected(raw,m)
        if timed:events[t*2+1].record()
        previous,memory,fixed,_,ref,_=net.receive(obs,m,previous,memory,eps,idx,delayed and t>=2)
        if timed:events[t*2+2].record()
        if fixed is not None:late[-1]=fixed
        images.append(memory.image); late.append(memory.image);refs.append(ref);masks.append(m)
    if timed:torch.cuda.synchronize()
    elapsed=time.perf_counter()-begin
    if timed:
        wall=np.array([events[2*j].elapsed_time(events[2*j+2]) for j in range(len(x))])
        pick=np.array([events[2*j].elapsed_time(events[2*j+1]) for j in range(len(x))])
        times={'cold_ms':float(wall[0]),'warm_ms':float(wall[1:].mean()),
            'select_mask_ms':float(pick[1:].mean()),'wall_s':elapsed,'fps':len(x)/elapsed}
    m=torch.stack(masks)
    if (m.sum(-1)!=net.spec.lines).any() or (net.required&~m).any():raise ValueError('measurement count')
    # Some replay banks can compute a same-mask reference off the timed path.
    if hasattr(net,'reference'):
        ref=net.reference(x,m)
    else:
        ref=torch.stack(refs)
    return torch.stack(images),torch.stack(late),ref,m,times

@torch.no_grad()
def validation(net,root,val,device):
    net.eval()
    results=[]
    for i,row in enumerate(val):
        raw,y,_=batch_data(root,[row],device)
        a,b,_,_,_=run_sequence(net,raw,700000+i)
        val0=measures(a[:,0],y[:,0],False)['psnr']
        val1=measures(b[:,0],y[:,0],False)['psnr']
        results.append(dict(group=row['group'],now=val0,lag=val1))
    return grouped(results,['now','lag'])

def grouped(rows,keys):
    groups=sorted(set(s['group'] for s in rows))
    data={g:{k:float(np.mean([r[k] for r in rows if r['group']==g])) for k in keys} for g in groups}
    return {k:float(np.mean([v[k] for v in data.values()])) for k in keys}

@torch.no_grad()
def evaluate(net,root,test,device,dst):
    net.eval()
    results=[]; examples=[]; selection=[]; seen=set()
    for i,row in enumerate(test):
        raw,y,_=batch_data(root,[row],device)
        truth=y[:,0]
        k=row['key'];seed=810000+i
        if row['width'] not in seen:
            run_sequence(net,raw[:3],seed)
            seen.add(row['width'])
        instant,_,_,mask0,elapsed=run_sequence(net,raw,seed,delayed=False,timing=True)
        for c in (False,True):
            a,b,ref,m,lat=run_sequence(net,raw,seed,control=c,timing=not c)
            a,b,ref,m=a[:,0],b[:,0],ref[:,0],m[:,0]
            if not c and (not torch.equal(mask0[:,0],m) or not torch.allclose(instant[:,0],a,atol=1e-6,rtol=1e-6)):
                raise ValueError('delayed branch affected decisions')
            r=dict(key=k,group=row['group'],source=row['source'],frames=row['frames'],
                  width=row['width'],lines=row['lines'],arm='random' if c else 'active',
                  actual=float(m.float().mean()),coverage=float(m.any(0).float().mean()),
                  overlap=float((m[1:]&m[:-1]).sum(-1).float().mean()/row['lines']))
            fixed=getattr(net,'fixed_reader',False)
            modes=(('now',a),('raw',ref)) if fixed else (('now',a),('lag',b),('raw',ref))
            for mode,w in modes:
                r.update({mode+'_'+k:v for k,v in measures(w,truth).items()})
                if not net.mr:
                    if getattr(net,'enforce_measured',False):
                        r[mode+'_acquired_max_error']=float(((w-truth).abs()*m[:,None]).max())
                        if r[mode+'_acquired_max_error']>1e-6:raise ValueError('inconsistent active line')
                    r[mode+'_unmeasured_mae']=float(((w.clamp(0,1)-truth).abs()*(~m[:,None])).mean()/(1-r['actual']))
            if not c and elapsed and lat:
                r.update({'now_'+key:v for key,v in elapsed.items()})
                if not fixed:r.update({'lag_'+key:v for key,v in lat.items()})
            selection.append({'key':k,'arm':r['arm'],'mask':np.packbits(m.cpu().numpy(),axis=-1).tobytes().hex()})
            results.append(r)
            if not c and i in (0,len(test)//2):
                t=len(m)//2
                frames=[truth[t],ref[t],a[t]] if fixed else [truth[t],ref[t],a[t],b[t]]
                examples.append(dict(key=k,t=t,images=torch.stack(frames).clamp(0,1).cpu().numpy(),mask=m.cpu().numpy()))
    for j,entry in enumerate(examples):np.savez_compressed(dst/('example%d.npz'%j),**entry)
    return results,selection
