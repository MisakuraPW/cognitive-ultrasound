"""OCMR post-lock intervention. Same parent, change ONLY one entire prospective plan.

This is a retrospective simulation on fully sampled, phase-binned cine. The
clock counts paid measurement sweeps and is not a scanner timing claim.
"""
from dataclasses import replace
from collections import defaultdict
from pathlib import Path
import json
import os

import numpy as np
import torch
from cognitive_ultrasound.field_mechanism import write_json,write_rows
from mri31.physics import encode
from mri31.transport import Belief, Schedule, System, receive
from mri31.run import INDEX,batches,norm,key_seed,metrics,table,sha
from mri31.run_transport import check_split
from .flow import solve,energy_parts
from .audit import paired

SOLVERS=("E1","E2","E4","E8","H2","H4","H8","H16","H32")


def at(system,inputs,key,rec=None):
    def v(x,t):
        return system.flow.velocity(x,inputs.innovation,inputs.condition,t)
    p=solve(inputs.source,v,key,rec)
    return Belief(p,inputs.source.mean(1),inputs.innovation.mean(1))


def reassociate(b,global_only):
    p=b.particles
    shift=torch.arange(p.size(0),device=p.device) if not global_only else 1
    idx=(torch.arange(p.size(1),device=p.device)[None]+(
        shift[:,None] if not global_only else shift))%p.size(1)
    return replace(b,particles=p.gather(1,idx[:,:,None,None].expand_as(p)))


def plan(system,point,inputs,geom,sch,solvers=SOLVERS):
    """No measured values outside point.tape can enter the compared plans."""
    native="E4" if point.tape.sweep==1 else "E2"
    p=point.belief.particles
    tape=point.tape
    def act(b):
        return system.planner(tape,b,geom,sch.q,schedule=sch)
    ref=at(system,inputs,"H32")
    ref_action=act(ref)
    base=act(point.belief)
    plans={}
    work=[]
    def record(t,h,x,v,y):
        work.append(energy_parts(x,v,h,y))
    for key in (*solvers,"global","local","mean"):
        if key in ("global","local"):
            b=reassociate(point.belief,key=="global")
        elif key=="mean":
            b=replace(point.belief,particles=p.mean(1,keepdim=True).expand_as(p))
        elif key=="H32":
            b=ref
        else:
            b=at(system,inputs,key,record if key==native else None)
        if key==native:
            torch.testing.assert_close(p,b.particles,atol=2.e-6,rtol=1.e-5)
        a=act(b)
        if (a.delta&tape.mask).any() or not (a.delta.sum(1)==sch.q).all():
            raise ValueError("ineligible whole-sweep action")
        if key==native and not torch.equal(a.delta,base.delta):
            raise ValueError("solver instrumentation changed deployed action")
        # Fixed complex measurement operator from the paid calibration data.
        # No image magnitudes are used to synthesize coil phases.
        diff=encode(b.particles.mean(1)-ref.particles.mean(1),tape.sens)
        def unseen(z):
            return z.masked_fill(tape.mask[:,None,None],0.).abs().square().sum((1,2,3))
        normref=unseen(encode(ref.particles.mean(1),tape.sens))
        rel=(unseen(diff).sum()/normref.sum().clamp_min(1.e-10)).sqrt()
        err=(a.scores[~tape.mask]-base.scores[~tape.mask]).abs()
        stats=dict(swaps=(a.delta&~base.delta).float().sum(1).mean().item(),
                   swaps_ref=(a.delta&~ref_action.delta).float().sum(1).mean().item(),
                   max_unary_diff=err.max().item(),relative_projected_error=rel.item(),
                   rmse=(b.particles-ref.particles).abs().square().mean().sqrt().item())
        plans[key]=(a,stats)
    if not work:
        raise ValueError("missing deployed solver")
    geom_info={k:torch.stack([v[k] for v in work]).mean().item() for k in ("center","inner","energy","quadratic","dvar","linear")}
    geom_info['identity_max']=torch.stack([v['error'].amax() for v in work]).max().item()
    return plans,native,geom_info


def branch(system,point,action,meta,sch,seed,y,truth):
    """Reveal only the sealed new plan, revert to the native update, finish this budget."""
    tape=receive(y,action.delta,sch.q,point.tape)
    point,_=system.update(tape,point.belief,seed,action)
    while point.tape.sweep<sch.beats:
        point,_=system.step(y,point,meta,sch.q,seed,schedule=sch)
    image,fit=system.reconstruct(point)
    mask=point.tape.mask
    if not (mask.sum(1)==sch.k).all():
        raise ValueError("total budget")
    error=(fit[:,0]-y).abs().square()
    if error.masked_fill(~mask[:,None,None],0.).amax().item()!=0.:
        raise ValueError("data consistency")
    values=metrics(image[:,0],truth,truth.amax().clamp_min(1.e-9))
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("nonfinite image")
    return values,error.sum((1,2)),mask


def event(system,point,inputs,meta,sch,seed,y,truth,solvers=SOLVERS):
    plans,native,geo=plan(system,point,inputs,meta,sch,solvers)
    # No measurements have been revealed to the planner since the initial prefix.
    result={}
    def read(action):
        key=action.delta.cpu().contiguous().numpy().tobytes()
        if key not in result:
            result[key]=branch(system,point,action,meta,sch,seed,y,truth)
        return result[key]
    base,err,mask=read(plans[native][0])
    rows=[]
    target=y.abs().square().sum((1,2))
    for key,(action,tr) in plans.items():
        vals,other,mask_b=read(action)
        unseen=~(mask|mask_b)
        den=target[unseen].sum().clamp_min(1.e-10)
        rows.append(dict(R=sch.r,actual=sch.w/sch.k,t=point.tape.sweep,lines=sch.k,q=sch.q,
            arm=key,deployed=native,**tr,**geo,**vals,
            final_swaps=(mask_b&~mask).float().sum(1).mean().item(),
            d_psnr=vals["psnr"]-base["psnr"],d_ssim=vals["ssim"]-base["ssim"],
            abs_d_psnr=abs(vals["psnr"]-base["psnr"]),
            d_common_nmse=((other-err)[unseen].sum()/den).item(),
            common_nmse=(other[unseen].sum()/den).item(),common=int(unseen.sum())))
    return rows


def evaluate(system,y,truth,meta,sch,seed,solvers=SOLVERS):
    p,u=system.cold(y,sch,seed,meta)
    rows=[]
    for j in range(1,sch.beats):
        rows.extend(event(system,p,u,meta,sch,seed,y,truth,solvers))
        if j+1<sch.beats:
            p,u=system.step(y,p,meta,sch.q,seed,schedule=sch)
    return rows


def summarize(folder,rows,slices):
    table=defaultdict(lambda:defaultdict(list))
    for r in rows:
        table[(r["R"],r["t"],r["arm"])][r["source"]].append(r)
    out=[]
    n_sources=len({r['source'] for r in rows})
    if len(table)!=4*(len(SOLVERS)+3):
        raise ValueError("missing intervention")
    for (rate,t,k),groups in sorted(table.items()):
        if len(groups)!=n_sources or sum(map(len,groups.values()))!=slices:
            raise ValueError("unequal groups")
        row=dict(R=rate,t=t,arm=k,n_sources=n_sources,slices=slices)
        for key in ("actual","swaps","swaps_ref","final_swaps","relative_projected_error","rmse",
                    "psnr","ssim","abs_d_psnr","d_psnr","d_ssim","d_common_nmse","common_nmse",
                    "center","inner","energy","quadratic","dvar","linear","max_unary_diff"):
            means=[np.mean([a[key] for a in z]) for z in groups.values()]
            row[key]=np.mean(means)
            if key in ("d_psnr","d_common_nmse"):
                z=paired(means)
                row[key+"_lo"]=z["lo"]
                row[key+"_hi"]=z["hi"]
        out.append(row)
    write_rows(folder/"summary.csv",out)
    return dict(slices=slices,sources=n_sources,rows=len(rows),
                max_identity_error=max(r["identity_max"] for r in rows),
                global_swaps=max(r["swaps"] for r in rows if r["arm"]=="global"))


@torch.inference_mode()
def main(out,root,data,d):
    base=Path(os.environ["P33_MR"])
    task=out.name.removeprefix("cine-")
    src=base/task
    meta=json.loads((src/"ok.json").read_text())
    lock=json.loads((src/"lock.json").read_text())
    sig=sha(src/"best.pt")
    training_commits={"transport":"827f86cf2ecf90e94276bd0f0ed0e7e16e582ff2",
                      "horizon":"fe0462f10966ceb28173c8b4a1b06e54ed7c4561"}
    if (task not in training_commits or meta["task"]!=task or
            meta["revision"]!=training_commits[task] or
            meta["index"]!=INDEX or sig!=lock["sha"] or meta["weights"]!=sig or
            meta["epoch"]!=lock["epoch"]):
        raise ValueError("no locked OCMR model")
    split=table(base)
    check_split(split)
    torch.backends.cudnn.deterministic=True
    net=System(budgeted=task=="horizon").to(d).eval().requires_grad_(False)
    net.load_state_dict(torch.load(src/"best.pt",weights_only=True,map_location=d),strict=True)
    result=dict(task=task,training_sha=sig,epoch=meta["epoch"],training_rev=meta["revision"],
                precision="native BF16 autocast for convolutions, complex64 state")
    for s in ("val","test"):
        dst=out/s
        dst.mkdir(exist_ok=True)
        paths=split[s]
        ids=sorted({r["group"] for r in paths})
        allrows=[]
        for i,((row,),raw,geom) in enumerate(batches(base/"pack",[[r] for r in paths],d)):
            path=dst/f"part{i:03d}.json"
            if not path.exists():
                part=[]
                for rate in (8,4):
                    sch=net.protocol(Schedule(row["width"],rate))
                    _,y,truth=norm(raw,sch)
                    probe=evaluate(net,y[:,0],truth[:,0],geom,sch,key_seed(row["key"]))
                    part.extend(dict(source=ids.index(row["group"]),slice=i,phases=len(y),**v) for v in probe)
                write_json(path,part)
                print(s,i+1,len(paths),len(part),flush=True)
            allrows+=json.loads(path.read_text())
        write_rows(dst/"cases.csv",allrows)
        result[s]=summarize(dst,allrows,len(paths))
        if result[s]["sources"]!=len(ids):
            raise ValueError("incomplete split")
        write_json(out/"result.json",result)
    if sha(src/"best.pt")!=sig:
        raise ValueError("weight change")
    return result
