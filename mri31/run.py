"""One model per GPU allocation. Every epoch covers the full train and val splits."""
import time, math, json, sys, os, hashlib, random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from meas27.training import ssim
from .physics import Budget, reveal, rss, scale_from_center, adj, encode
from .model import Model, reconstruction_loss
from .pack import dump

SEED=811
EPOCHS=24
SPAN=4
PROTOCOLS=tuple((p,r) for p in ('total','outer') for r in (4,6,8))
INDEX='7319781253f33f21bb5a679394013006ae18279e3ae46b138568ef0172948123'

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def table(base):
    folder=base/'pack'
    if not (folder/'ok.json').exists() or sha(folder/'index.json')!=INDEX:
        raise ValueError('wrong OCMR cache')
    items=json.loads((folder/'index.json').read_text())
    return {s:[r for r in items if r['split']==s] for s in ('train','val','test')}

def groups(rows,epoch,wide=False):
    rng=random.Random(161*epoch+SEED)
    sets=defaultdict(list)
    for r in rows:
        sets[tuple(r[k] for k in ('height','width','coils','frames','averages'))].append(r)
    out=[]
    for (x,w,c,t,a),items in sets.items():
        cap=min(4,max(1,(74000 if wide else 112000)//(x*w)))
        rng.shuffle(items)
        for j in range(0,len(items),cap):out.append(items[j:j+cap])
    rng.shuffle(out)
    return out

def read(folder,rows):
    # All repetitions are paid for, combined coherently with equal weights.
    arrays=[]
    geo=[]
    for r in rows:
        u=np.load(folder/(r['key']+'.npy'),mmap_mode='r')
        if u.shape!=tuple(r[k] for k in ('frames','averages','coils','height','width')):
            raise ValueError(r['key'])
        arrays.append(u.mean(axis=1))
        g=r['geometry']
        geo.append([r['coils']/32,r['width']/(g['fov_y'] or r['width']),
                    r['height']/(g['fov_x'] or r['height']),(g['tr'] or 0)/50])
    return torch.from_numpy(np.stack(arrays,axis=1)),torch.tensor(geo,dtype=torch.float32)

def batches(folder,jobs,dev):
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(read,folder,jobs[0])
        for i,rows in enumerate(jobs):
            y,g=future.result()
            if i+1<len(jobs):future=pool.submit(read,folder,jobs[i+1])
            yield rows,y.to(dev),g.to(dev)

def norm(raw,budget):
    ctr=budget.center(raw.size(1),raw.device)
    scale=scale_from_center(raw[0],ctr)
    y=raw/scale[None,:,None,None,None]
    gt=rss(y.flatten(0,1)).unflatten(0,y.shape[:2])
    return ctr,y,gt

def cold(ctr):
    return torch.rand(1,ctr.size(1),device=ctr.device,
            generator=torch.Generator(device=ctr.device).manual_seed(SEED+ctr.size(1))).expand_as(ctr)

def training_step(net,opt,raw,meta,ep,ib,nb,updates,budget):
    ctr,y,gt=norm(raw,budget)
    t,b,_,h,w=y.shape
    old=mem=None
    stats=raw.real.new_zeros(5)
    rng=random.Random(SEED+ep*10000+ib)
    cold_mask=cold(ctr)
    draw=torch.rand(t,b,w,device=y.device)
    draw[0]=cold_mask
    train_noise=torch.randn(t,b,4,4,h,w,device=y.device) if net.use else None
    # Vary exchanged subset sizes. No candidate readouts enter the actual history.
    for first in range(0,t,SPAN):
        opt.zero_grad(set_to_none=True)
        end=min(first+SPAN,t)
        loss=0.
        for i in range(first,end):
            full=y[i]
            noise=train_noise[i] if net.use else None
            mix=ep<=3 or rng.random()<(.38 if ep<=9 else .12) or not net.use
            mode=rng.choice(('random','broad','tight')) if mix and i else 'active'
            with torch.autocast(device_type=y.device.type,dtype=torch.bfloat16,enabled=y.is_cuda):
                pilot=reveal(full,ctr)
                m,scores=net.choose(old,pilot,ctr,meta,budget,draw[i], 'active')
                if mix and i:
                    m,_=net.choose(old,pilot,ctr,meta,budget,draw[i],mode)
                obs=reveal(full,m)
                st,inp,ctx=net.update(old,obs,m,ctr,noise)
                next_mem,im,late,fit=net.reconstruct(st,inp,obs,m,mem,True)
                rec=reconstruction_loss(im,fit,gt[i],full)
                lag=rec.new_zeros(b) if late is None else (late-gt[i-1]).abs().mean((1,2))
                fm=rec.new_zeros(b) if not net.use else net.fm.supervise(st,ctx,full,y[min(i+1,t-1)],i+1<t)
                act=rec.new_zeros(b)
                if scores is not None and (i+ib+ep)%3==0:
                    n=min(budget.k-budget.acs,rng.choice([1,1,3,5]))
                    act=net.exchanges(full,gt[i],old,mem,m,ctr,noise,torch.rand(b,4,w,device=y.device),scores,n)
                train=rec+.4*lag+.4*fm+.08*act
                loss=loss+train.mean()/(end-first)
                stats+=torch.stack([train,rec,lag,fm,act]).detach().sum(1)
                old,mem=st,next_mem
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        p=((ep-1)+(ib+first/t)/nb)/EPOCHS
        opt.param_groups[0]['lr']=.00035*min(1.,(updates+1)/75)*(.08+.92*.5*(1+math.cos(math.pi*p)))
        opt.step()
        updates+=1
        old,mem=old.stop(),mem.stop()
    return stats,updates

def metrics(images,truth,peak):
    diff=images-truth
    err=diff.square().mean((1,2))
    out=dict(psnr=(20*peak.log10()-10*err.clamp_min(1e-14).log10()).mean(),
             ssim=ssim(images/peak,truth/peak).mean(),mae=diff.abs().mean()/peak,
             nmse=err.mean()/truth.square().mean().clamp_min(1e-12),
             temporal_mae=diff.diff(dim=0).abs().mean()/peak)
    return {k:v.item() for k,v in out.items()}

@torch.no_grad()
def rollout(net,y,g,ctr,budget,seed,lag,timing=False,forced=None):
    t,b,_,h,w=y.shape
    gen=torch.Generator(device=y.device).manual_seed(seed)
    bb=mem=None
    masks=[]; images=[]; late=[]; forecasts=[];variances=[]
    pair=[]; values=[]
    timed=timing and y.is_cuda
    if timed:
        events=[torch.cuda.Event(enable_timing=True) for _ in range(3*t+1)]
        for e in events:e.record()
        torch.cuda.synchronize()
    start=time.perf_counter()
    if timed:events[0].record()
    for i in range(t):
        full=y[i]
        with torch.autocast(device_type=y.device.type,dtype=torch.bfloat16,enabled=y.is_cuda):
            rnd=cold(ctr) if not i else torch.rand(b,w,device=y.device,generator=gen)
            noise=torch.randn(b,4,4,h,w,device=y.device,generator=gen) if net.use else None
            if forced is None:
                mask,_=net.choose(bb,reveal(full,ctr),ctr,g,budget,rnd)
            else:mask=forced[i]
            obs=reveal(full,mask)
            if timed: events[3*i+1].record()
            bb,inp,_=net.update(bb,obs,mask,ctr,noise)
            if timed: events[3*i+2].record()
            mem,now,prev,fit=net.reconstruct(bb,inp,obs,mask,mem,lag)
            masks.append(mask)
            images.append(now)
            late.append(now)
            if prev is not None:late[-2]=prev
            if lag and net.use:
                forecasts.append((bb.forecast.mean(1),bb.maps,bb.spread))
            if lag:values.append((fit,obs))
        if timed: events[3*i+3].record()
    if timed:torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    times={}
    if timed:
        x=np.array([[events[3*j+k].elapsed_time(events[3*j+k+1]) for k in range(3)] for j in range(t)])
        warm=x[1:].sum(1)
        times=dict(cold_ms=float(x[0].sum()),warm_ms=float(warm.mean()),warm_p95_ms=float(np.quantile(warm,.95)),
             choose_ms=float(x[1:,0].mean()),update_ms=float(x[1:,1].mean()),reader_ms=float(x[1:,2].mean()),
             feedback_ms=float((x[:-1,1]+x[1:,0]).mean()),wall_s=elapsed,fps=t*b/elapsed)
    m=torch.stack(masks)
    if not torch.all((m.sum(-1)==budget.k)) or (ctr[None]&~m).any():
        raise RuntimeError('illegal budget')
    if lag:
        # Post-hoc diagnostics outside the measured interval. No access during inference.
        dc=torch.stack([(reveal(k,z)-v).abs().amax() for (k,v),z in zip(values,m)])
        if not (dc==0).all():raise RuntimeError('failed DC')
        times['measured_max']=dc.max().item()
        if forecasts:
            for (forecast,s,sd),target in zip(forecasts[:-1],y[1:]):
                err=(forecast-adj(target,s)).abs()
                ky=(target-encode(forecast,s)).abs().square().sum((1,2))
                den=target.abs().square().sum((1,2))
                row=[ky.sum()/den.sum().clamp_min(1e-9),
                     (ky*(~ctr)).sum()/(den*(~ctr)).sum().clamp_min(1e-9),
                     (err*sd).mean()-err.mean()*sd.mean(),err.mean(),sd.mean()]
                pair.append(torch.stack(row))
            diag=torch.stack(pair).mean(0).tolist()
            times.update(dict(zip(('future_coil_nmse','future_outer_nmse','spread_error_cov','forecast_mae','spread'),diag)))
    return torch.stack(images),torch.stack(late),m,times

def key_seed(key):
    return SEED+int(hashlib.sha256(key.encode()).hexdigest()[:7],16)

def macro(rows,key):
    d=defaultdict(list)
    for a in rows: d[a['group']].append(a[key])
    return float(np.mean([np.mean(v) for v in d.values()]))

@torch.no_grad()
def validate(net,folder,rows,dev):
    net.eval()
    logs=defaultdict(list)
    for batch,x,g in batches(folder,groups(rows,0,True),dev):
        for protocol,r in PROTOCOLS:
            bud=Budget(x.size(-1),r,protocol)
            ctr,y,truth=norm(x,bud)
            image=rollout(net,y,g,ctr,bud,key_seed(batch[0]['key']),False)[0]
            peak=truth.amax((0,2,3))
            ps=(20*peak.log10()-10*(image-truth).square().mean((2,3)).clamp_min(1e-14).log10()).mean(0)
            logs[f'{protocol}{r}'].extend(dict(group=row['group'],psnr=p) for row,p in zip(batch,ps.tolist()))
    return {k:macro(v,'psnr') for k,v in logs.items()}

def encode_mask(m):
    return np.packbits(m[:,0].cpu().numpy(),axis=-1).tobytes().hex()

def decode_mask(s,budget,dev):
    a=np.frombuffer(bytes.fromhex(s),dtype=np.uint8).reshape(-1,(budget.w+7)//8)
    return torch.from_numpy(np.unpackbits(a,axis=-1)[:,:budget.w].astype(bool)).to(dev)[:,None]

@torch.no_grad()
def test(net,folder,rows,dev,out,force=None):
    net.eval()
    records=[]
    warmed=set()
    for i,(batch,raw,g) in enumerate(batches(folder,[[r] for r in rows],dev)):
        row=batch[0]
        for protocol,r in PROTOCOLS:
            budget=Budget(row['width'],r,protocol)
            ctr,y,truth=norm(raw,budget)
            peak=truth.max().clamp_min(1e-9)
            k=(row['key'],protocol,r)
            frozen=decode_mask(force[k],budget,dev) if force is not None else None
            seed=key_seed(row['key'])
            # Forced replay is a different timing boundary. Warm up shapes only.
            shape=(*y.shape[2:],budget.k)
            if shape not in warmed:
                rollout(net,y[:3],g,ctr,budget,seed,True,False,None if frozen is None else frozen[:3])
                warmed.add(shape)
            result=dict(key=k[0],scanner=row['scanner'],view=row['view'],group=row['group'],frames=len(y),
                        repeats=row['averages'],readouts=len(y)*budget.k*row['averages'],**budget.info())
            if force is None:
                now,_,m,t=rollout(net,y,g,ctr,budget,seed,False,True)
                result['timing']=t
            direct,late,mask,t=rollout(net,y,g,ctr,budget,seed,True,True,frozen)
            if force is None and (not torch.equal(m,mask) or not torch.allclose(direct,now,atol=2e-5,rtol=1e-5)):
                raise ValueError('lookahead changed the causal stream')
            result.update(timing_lag=t,instant=metrics(direct[:,0],truth[:,0],peak),
                          lag1=metrics(late[:,0],truth[:,0],peak),mask=encode_mask(mask))
            result['free_overlap']=float((mask[:-1]&mask[1:]&~ctr).float().sum(-1).mean()/(budget.k-budget.acs))
            records.append(result)
        if i%5==0:
            dump(out/'progress.json',records)
            print('test sequence',i+1,'/',len(rows))
    dump(out/'test.json',records)
    return records

def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)

def main(mode,out):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA BF16 required')
    base=out.parent
    split=table(base)
    folder=base/'pack'
    dev=torch.device('cuda')
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    net=Model(mode).to(dev,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=3.5e-4,weight_decay=.0001)
    spec=dict(revision=os.environ['M31_REV'],mode=mode,seed=SEED,epochs=EPOCHS,unroll=net.steps,width=net.width,
              checkpoint_metric='equal protocol mean of full validation macro immediate PSNR',
              parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
              gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),precision='bf16 convolutions, complex64 FFT and FP32 accumulation',
              samples={k:[len({u['group'] for u in v}),len(v),sum(u['frames'] for u in v)] for k,v in split.items()},
              index=INDEX)
    print(spec)
    dump(out/'spec.json',spec)
    log=[]; updates=0; best=-math.inf; best_epoch=0; resume=0
    if (out/'resume.pt').exists():
        state=torch.load(out/'resume.pt',map_location='cpu',weights_only=True)
        if state['spec']!=spec:raise ValueError('different run')
        net.load_state_dict(state['model']);opt.load_state_dict(state['opt'])
        log=state['log'];updates=state['updates'];best=state['best'];best_epoch=state['epoch'];resume=state['next']
        torch.cuda.set_rng_state(state['rng'])
    for ep in range(len(log)+1,EPOCHS+1):
        net.train()
        tr=groups(split['train'],ep,True)
        sums=torch.zeros(5,device=dev);start=time.perf_counter()
        if resume:
            sums+=state['sums'].to(dev);start-=state['elapsed']
        def checkpoint(pos):
            save(dict(spec=spec,model=net.state_dict(),opt=opt.state_dict(),log=log,updates=updates,best=best,
                 epoch=best_epoch,next=pos,rng=torch.cuda.get_rng_state(),sums=sums,elapsed=time.perf_counter()-start),out/'resume.pt')
        for i,(rows,raw,g) in enumerate(batches(folder,tr[resume:],dev),start=resume):
            # Balanced rates independent of anatomy; schedule changes with epoch.
            protocol,r=PROTOCOLS[(i+ep-1)%len(PROTOCOLS)]
            stats,updates=training_step(net,opt,raw,g,ep,i,len(tr),updates,Budget(raw.size(-1),r,protocol))
            sums+=stats
            if i==0 or (i+1)%20==0:
                print('epoch',ep,'batch',i+1,'/',len(tr),'step',updates,'peak_GiB',
                      round(torch.cuda.max_memory_allocated()/2**30,2),'elapsed',round(time.perf_counter()-start,1))
            if (i+1)%40==0 and i+1<len(tr):checkpoint(i+1)
        resume=0
        train_loss=(sums/spec['samples']['train'][2]).tolist()
        train_s=time.perf_counter()-start
        val=validate(net,folder,split['val'],dev)
        score=float(np.mean(list(val.values())))
        if not math.isfinite(score):raise ValueError('validation')
        log.append(dict(epoch=ep,updates=updates,train_terms=train_loss,train_s=train_s,
                        val_s=time.perf_counter()-start-train_s,val=val,score=score))
        if score>best:
            best=score;best_epoch=ep
            save(net.state_dict(),out/'best.pt')
        print(log[-1], 'best',best_epoch)
        dump(out/'history.json',log)
        checkpoint(0)
    digest=sha(out/'best.pt')
    net.load_state_dict(torch.load(out/'best.pt',map_location=dev,weights_only=True))
    dump(out/'lock.json',dict(sha=digest,epoch=best_epoch,val=best))
    start=time.perf_counter()
    rows=test(net,folder,split['test'],dev,out)
    if len(rows)!=47*len(PROTOCOLS) or digest!=sha(out/'best.pt'):raise RuntimeError('test incomplete')
    dump(out/'ok.json',dict(**spec,updates=updates,best_epoch=best_epoch,val=best,test_s=time.perf_counter()-start,
          weights=digest,peak_bytes=torch.cuda.max_memory_allocated(),records=len(rows)))

if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
