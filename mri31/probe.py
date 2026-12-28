"""Matched perturbation study. No changes to training, model selection or primary test.
Clean trajectories used in the counterfactual are unavailable to a deployed scanner."""
import sys, json
from pathlib import Path
from collections import defaultdict
import torch
import numpy as np
from .run import (Model, batches, PROTOCOLS, Budget, norm, rollout, metrics, key_seed,
                  decode_mask, table, INDEX)
from .report import ready, item, paired, write
from .pack import dump

MODELS=('past','pilot','geom','joint')
CASES=(('mild',.015,0.),('strong',.045,0.),('correlated',.045,.45))

def perturb(y,seed):
    t,b,c,h,w=y.shape
    start=t//2
    generator=torch.Generator(device=y.device).manual_seed(seed+7201)
    def draw(n):
        return torch.randn(t-start,b,n,h,w,dtype=y.dtype,device=y.device,generator=generator)
    ind=draw(c)
    common=draw(1)
    for name,rms,rho in CASES:
        # E sum_c |eta_c(x,ky)|^2 = rms^2, same at all positions by unitarity.
        # Unchanged native complex coils. Noise first, masking inside the rollout.
        z=y.clone()
        z[start:]+=(rms/c**.5)*((1-rho)**.5*ind+rho**.5*common)
        yield name,z

def disagreement(x,y,ctr,n):
    return (x&~y&~ctr).float().sum(-1)/n

@torch.no_grad()
def probe(net,y,g,ctr,bud,seed,target,cached,identity):
    clean,_,cm,_=rollout(net,y,g,ctr,bud,seed,False)
    start=len(y)//2
    n=bud.k-bud.acs
    peak=target.max().clamp_min(1e-9)
    truth=target[start:,0]
    before=metrics(clean[start:,0],truth,peak)
    offset=disagreement(cm,cached,ctr,n).mean().item()
    rows=[]
    for case,z in perturb(y,seed):
        im,_,mask,_=rollout(net,z,g,ctr,bud,seed,False)
        held,_,_,_=rollout(net,z,g,ctr,bud,seed,False,forced=cm)
        if not torch.equal(mask[:start],cm[:start]) or not torch.allclose(im[:start],clean[:start],atol=2e-5,rtol=1e-5):
            raise RuntimeError('perturbation changed its prefix')
        if net.mode=='past' and not torch.equal(mask[start],cm[start]):
            raise RuntimeError('past policy accessed the perturbed pilot')
        adaptive=metrics(im[start:,0],truth,peak)
        fixed=metrics(held[start:,0],truth,peak)
        frac=disagreement(mask,cm,ctr,n)[start:]
        rows.append(dict(**identity,model=net.mode,condition=case,first_changed=frac[0].item(),
                         changed=frac.mean().item(),clean_repeat_gap=offset,
                         clean_psnr=before['psnr'],adaptive_psnr=adaptive['psnr'],replay_psnr=fixed['psnr'],
                         delta_replay=adaptive['psnr']-fixed['psnr'],delta_clean=adaptive['psnr']-before['psnr'],
                         adaptive_ssim=adaptive['ssim'],delta_replay_ssim=adaptive['ssim']-fixed['ssim'],
                         nmse=adaptive['nmse'],temporal_mae=adaptive['temporal_mae']))
    return rows

def summarize(rows,out):
    clusters=defaultdict(list)
    for r in rows:clusters[r['condition'],r['R'],r['model'],r['group']].append(r)
    values=defaultdict(lambda:defaultdict(dict))
    for (case,r,m,g),items in clusters.items():
        values[case,r][m][g]={k:np.mean([z[k] for z in items]) for k in items[0]
                              if k not in ('model','condition','key','group','R','scanner')}
    stats=[];contrasts=[]
    for (case,r),models in sorted(values.items()):
        for m,group in models.items():
            avg={k:np.mean([z[k] for z in group.values()]) for k in next(iter(group.values()))}
            stats.append(dict(condition=case,R=r,model=m,files=len(group),**avg))
        for a,b in [('pilot','past'),('geom','pilot'),('joint','geom')]:
            for k in ('first_changed','changed','adaptive_psnr','delta_clean','delta_replay'):
                contrasts.append(dict(condition=case,R=r,model=a,control=b,metric=k,
                                      **paired(models[a],models[b],k)))
    write(out/'condition_macro.csv',stats)
    write(out/'condition_paired.csv',contrasts)

def main(out):
    base=out.parent
    rows=table(base)['test']
    expect={(r['key'],p,k) for r in rows for p,k in PROTOCOLS}
    dev=torch.device('cuda')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    results=[]; weights={}
    for arm in MODELS:
        active,done=ready(base,arm,expect)
        weights[arm]=done['weights']
        cached={item(x):x['mask'] for x in active}
        net=Model(arm).to(dev,memory_format=torch.channels_last).eval()
        net.load_state_dict(torch.load(base/arm/'best.pt',map_location=dev,weights_only=True))
        for i,(batch,raw,g) in enumerate(batches(base/'pack',[[r] for r in rows],dev)):
            row=batch[0]
            for p,r in PROTOCOLS:
                if p!='total':continue
                bud=Budget(row['width'],r,p)
                ctr,y,truth=norm(raw,bud)
                seed=key_seed(row['key'])
                masks=decode_mask(cached[row['key'],p,r],bud,dev)
                identity=dict(key=row['key'],group=row['group'],scanner=row['scanner'],R=r)
                results.extend(probe(net,y,g,ctr,bud,seed,truth,masks,identity))
            if i%5==0:print(arm,'test sequence',i+1,'/',len(rows))
        write(out/'conditions.csv',results)
    if len(results)!=len(rows)*3*len(CASES)*len(MODELS):raise ValueError('coverage')
    summarize(results,out)
    dump(out/'ok.json',dict(weights=weights,index=INDEX,cases=CASES,samples=len(results),
                            gpu=torch.cuda.get_device_name(),budgets='total',start='halfway through each cine'))

if __name__=='__main__':main(Path(sys.argv[1]))
