"""Matched-information source comparisons and fully independent policy rollouts."""
import numpy as np
import torch
from cognitive_ultrasound.field_model import masked
from cognitive_ultrasound.field_mechanism import write_rows,write_json
from cognitive_ultrasound.field_data import log
from cognitive_ultrasound.rb_model import ld
from .echo import (LOCKS,checkpoint,dataset,batches,rand,data_seed,top,
                   crps,candidates,delta,outcomes,pair_gap,EchoPath)
from .audit import paired

SHORT=("E1","E2","E4","E8","H2","H4","H8")
OLD=("fresh","direct","carry")


def closed(net,x,ns,seed):
    b=len(ns)
    d=x.device
    draw=rand(d,b,seed)
    all_b={k:None for k in SHORT}
    mem={k:None for k in SHORT}
    rows={k:[] for k in SHORT}
    cold=net.policy.cold_mask.expand(b,-1)
    for t in range(len(x)):
        e,i=draw()
        masks={k:cold if t==0 else net.policy.choose(z)[0] for k,z in all_b.items()}
        for k in SHORT:
            m=masks[k]
            path=EchoPath(net,masked(x[t],m),m,all_b[k])
            s=path(path.start(e,i),k if t else 'E4')
            a,late,*_=net.reader(masked(x[t],m),m,s.post[:,:,0],mem[k],t>=2)
            mem[k]=a
            all_b[k]=s
            def pack(pred,gt,active):
                mse=(pred-gt).square().mean((1,2))
                return [(4./mse.clamp_min(1e-12)).log10()*10*active,
                        (pred-gt).abs().mean((1,2))*active]
            active=(ns>t).float()
            now,mae=pack(a.image,x[t],active)
            # Official one-lag conventions: never revise first or last.
            lag=now*((ns==t+1)|(t==0)).float()
            if late is not None:
                lag=lag+pack(late,x[t-1],active)[0]
            mismatch=((m.sum(1)!=14)|(((a.image-x[t]).abs()*m[:,None]).flatten(1).amax(1)>0))
            user=(ns>t)&(t>0)
            sw=(m&~masks["E2"]).float().sum(1)
            rows[k].append(torch.stack([now,lag,mae,mismatch.float(),sw*user],1))
    metrics={}
    for k,r in rows.items():
        v=torch.stack(r).sum(0)
        for j,name in enumerate(("now","late","mae","violations","swaps")):
            metrics[k+'_'+name]=v[:,j]/(ns-int(name=="swaps"))
    return metrics


def sources(nets,x,ns,seed):
    # Everyone sees the same sequence of (position, readout) pairs. The output
    # reader, its state, the A/B masks and their realized losses are frozen to TD.
    parent=nets["fresh_TD"]
    b=len(ns)
    d=ns.device
    draw=rand(d,b,seed)
    other=rand(d,b,seed+3)
    rng=torch.Generator(device=d).manual_seed(seed+4)
    bs={k:None for k in OLD}
    total={}
    state=mem=None
    for t in range(len(x)):
        m=parent.policy.cold_mask.expand(b,-1) if state is None else parent.policy.choose(state)[0]
        y=masked(x[t],m)
        eps,idx=draw()
        state,mem,*_=parent.receive(y,m,state,mem,eps,idx,False)
        score=parent.policy(state)
        valid=(t>0 and t+1<len(x))
        if valid:
            eligible=(ns>t+1).float()
            masks=candidates(score,torch.rand(b,2,device=d,generator=rng)>.5)
            dm=delta(masks)
        pack={}
        for key,old in bs.items():
            net=nets[key]
            path=EchoPath(net,y,m,old)
            src=path.start(eps[:,:,:,:1],idx)
            fine=path(src,"E4" if t==0 else "E2")
            bs[key]=fine
            if not valid:
                continue
            # Integrator convergence addressed separately from the learned map.
            ref=path(src,"H16")
            v=net.policy(fine)
            r=net.policy(ref)
            def avg(x):
                return x.flatten(1).mean(1)
            def rms(x):
                return avg(x.square()).sqrt()
            pack[key]=dict(action=pair_gap(v,dm),ref=pair_gap(r,dm),
                displacement=rms(fine.forecast-path.ctr[:,None,1]-src[:,:,1]),
                endpoint=rms(fine.forecast-ref.forecast),
                sd=avg(fine.forecast.std(1,correction=0)),swap=(top(v)&~top(r)).float().sum(1),
                before=avg((old.forecast.mean(1)-ld(x[t])[:,:1]).square()),
                after=avg((fine.post.mean(1)-ld(x[t])[:,:1]).square()))
        if valid:
            loss=outcomes(parent,state,mem,masks,x[t],x[t+1],*other())['dual']
            gain=loss[:,:,1]-loss[:,:,0]
            for key,values in pack.items():
                action=values.pop("action")
                ref=values.pop("ref")
                values["crps"]=crps(bs[key].forecast,ld(x[t+1])[:,:1])
                for j,name in enumerate(("edge","block")):
                    values["flip_"+name]=(action[:,j].sign()!=ref[:,j].sign()).float()
                    values["value_"+name]=.5*action[:,j].sign()*gain[:,j]
                    values["ref_value_"+name]=.5*ref[:,j].sign()*gain[:,j]
                for k,v in values.items():
                    tkey=key+'_'+k
                    total[tkey]=total.get(tkey,0.)+v*eligible
    return {k:v/(ns-2) for k,v in total.items()}


@torch.inference_mode()
def main(out,root,data,d):
    nets={k:checkpoint(root,k,d) for k in LOCKS}
    names,lengths=dataset(root,out,data)
    result=dict(sha256={k:v[1] for k,v in LOCKS.items()})
    for split in ("val","test"):
        folder=out/split
        folder.mkdir(exist_ok=True)
        all_rows=[]
        for i,ids,x,ns in batches(data,names,lengths,split,d):
            dst=folder/f"part{i:03d}.json"
            if not dst.exists():
                seed=data_seed(split,i)
                a=closed(nets['fresh_TD'],x,ns,seed)
                z=sources(nets,x,ns,seed)
                rows={**a,**z}
                v=torch.stack(list(rows.values()),1).cpu().numpy()
                if not np.isfinite(v).all():
                    raise ValueError("non-finite replay")
                case_rows=[dict(case=int(c),**{k:float(value) for k,value in zip(rows,r)})
                           for c,r in zip(ids.tolist(),v)]
                write_json(dst,case_rows)
                log("rollouts",split=split,batch=i+1)
            else:
                import json
                case_rows=json.loads(dst.read_text())
            all_rows.extend(case_rows)
        if sorted(r['case'] for r in all_rows)!=list(range(len(names[split]))):
            raise ValueError("missing videos")
        write_rows(folder/"cases.csv",all_rows)
        summary=[]
        for key in all_rows[0]:
            if key=="case":
                continue
            arm,metric=key.split('_',1)
            ref='fresh' if arm in OLD else 'E2'
            x=np.asarray([r[key] for r in all_rows])
            if metric=="violations" and np.any(x):
                raise ValueError("budget or projection")
            diff=x-[r[ref+'_'+metric] for r in all_rows]
            p=paired(diff)
            summary.append(dict(arm=arm,metric=metric,mean=x.mean(),baseline=ref,
                                diff=p['mean'],lo=p['lo'],hi=p['hi']))
        write_rows(folder/"summary.csv",summary)
        result[split]=dict(cases=len(all_rows),frames=sum(lengths[split]),events=sum(lengths[split])-2*len(all_rows))
        write_json(out/"result.json",result)
    return result
