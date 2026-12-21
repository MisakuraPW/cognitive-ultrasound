"""Measurement-only risk calibration. No action or reconstruction is generated."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from torch.nn.functional import avg_pool2d, pad

TASKS=("now","next")
ALPHAS=(.0001,.003,.1)
ARMS=("sigma","base","update","spread")
ENDS=(2,18,27,35)


def low(x):
    return (x[:,::2]+x[:,1::2])*.5


def features(y,m,z):
    """One row per depth/line, constructed only from prefixes through this frame."""
    n=len(m)
    if z.shape!=(n,4,56,112) or y.shape!=(n,112,112) or m.shape!=(n,112):
        raise ValueError("shapes")
    if not (m.sum(1)==14).all():raise ValueError("14 lines")
    y=low(y)*m[:,None]
    mu=z.mean(1)
    sig=z.std(1,unbiased=False)
    def pool(x):
        return avg_pool2d(x[:,None],(3,5),stride=1,padding=(1,2),count_include_pad=False)[:,0]
    def grad(x):
        u=pad(x,(1,1),"replicate")
        return (u[...,2:]-u[...,:-2]).abs()*.5
    def prev(x):return torch.cat((x[:1],x[:-1]))
    t=torch.arange(n,device=m.device)[:,None]
    last=torch.where(m,t,-32).cummax(0).values
    age=(t-last).clamp_max(32)[:,None]/32
    col=torch.arange(112,device=m.device)
    dist=(col[:,None]-col).abs().masked_fill(~m[:,None],112).amin(-1)[:,None].float()/8
    depth=torch.linspace(-1,1,56,device=y.device)[None,:,None]
    d=mu-prev(mu)
    innov=(y-prev(mu))*m[:,None]
    innov=torch.cat((torch.zeros_like(innov[:1]),innov[1:]))
    g=grad(mu)
    a=d.abs()
    r=innov.abs()
    one=torch.ones_like(mu)
    base=[one,mu,mu.abs(),mu.square(),g,pool(g),pool(mu),pool(mu.square())-pool(mu).square(),
          depth,depth.square(),age,dist,dist.square(),m[:,None].float(),pool(y),pool(y.abs()),pool(y.square()),prev(y).abs()]
    change=[d,a,d.square(),pool(a),pool(d),r,pool(r),pool(innov),prev(a)]
    spread=[sig,sig.square(),pool(sig),grad(sig),sig*depth,sig*dist,sig*a,prev(sig)]
    assert [len(base),len(base)+len(change),len(base+change+spread)]==list(ENDS[1:])
    return torch.stack([x.expand_as(mu) for x in base+change+spread],-1)


def columns(j):
    return [0,ENDS[2]] if j==0 else list(range(ENDS[j]))


def examples(a,device):
    y,m,z=[torch.as_tensor(a[k],device=device) for k in ("y","mask","z")]
    m=m.bool()
    x=features(y,m,z)
    label=torch.as_tensor(a["label"],device=device)
    if not torch.equal(label*m[:,None],y):raise ValueError("measurement")
    truth=low(label)
    u=z.mean(1)
    for name,feat,e,ok in (("now",x[1:],truth[1:]-u[1:],~m[1:]),
                           ("next",x[:-1],truth[1:]-u[:-1],torch.ones_like(m[1:]))):
        yield name,feat,e.abs(),ok


def grams(a,device):
    rows=[]
    for _,x,e,ok in examples(a,device):
        v=torch.cat([x,e[...,None],e.square()[...,None]],-1)
        v=(v*ok[:,None,:,None]).flatten(0,2)
        # Keep the feature cache FP32, accumulate moments in FP64 per video.
        v=v.double()
        rows.append((v.T@v/(ok.sum()*56)).cpu().numpy())
    return np.stack(rows)


def fit(gram):
    """One coefficient bank per task. Last two channels target absolute and squared error."""
    dim=ENDS[-1]
    out=np.zeros((dim,len(ARMS),len(ALPHAS),2))
    for j in range(len(ARMS)):
        ix=columns(j)
        g=gram[np.ix_(ix,ix)]
        b=gram[ix,dim:]
        scale=np.maximum(g.diagonal()-g[0]**2,1e-9)
        scale[0]=0
        for k,lam in enumerate(ALPHAS):
            out[ix,j,k]=np.linalg.solve(g+lam*np.diag(scale),b)
    return out


def choose(train,dev):
    """Equal-case dev MSE, one penalty per output. No test data."""
    candidates=fit(train)
    size,na,nl,nt=candidates.shape
    v=candidates.reshape(size,-1)
    err=((dev[:size,:size]@v)*v).sum(0).reshape(na,nl,nt)
    err-=2*(dev[:size,None,None,size:]*candidates).sum(0)
    err+=dev.diagonal()[-2:]
    idx=err.argmin(1)
    coef=np.take_along_axis(candidates,idx[None,:,None,:],axis=2)[:,:,0]
    if not np.isfinite(coef).all():raise ValueError("coefficients")
    return dict(coefficients=coef.tolist(),penalty=np.array(ALPHAS)[idx].tolist(),
                dev_unclipped_mse=err.tolist())


def predict(features,model):
    c=features.new_tensor(model["coefficients"])
    v=features@c.flatten(1)
    v=v.unflatten(-1,(len(ARMS),2))
    return v[...,0].clamp_min(0),v[...,1].clamp_min(1.e-4)


def evaluate(a,device,models):
    rows=[]
    for name,x,e,ok in examples(a,device):
        risk,var=predict(x,models[name])
        truth=e.mean(1)
        area=ok[:,None].expand_as(e)
        target=e[area]
        truth=truth[ok].reshape(len(ok),-1)
        truth_center=truth-truth.mean(1,keepdim=True)
        for j,arm in enumerate(ARMS):
            p=risk[...,j][area]
            s=var[...,j][area]
            u=risk[...,j].mean(1)[ok].reshape_as(truth)
            c=u-u.mean(1,keepdim=True)
            corr=(c*truth_center).sum(1)/(c.norm(dim=1)*truth_center.norm(dim=1)).clamp_min(1e-12)
            covered=truth.gather(1,u.topk(14,1).indices).sum(1)
            row=dict(task=name,arm=arm,pixels=p.numel(),frames=len(ok),mse=(p-target).square().mean().item(),
                     nll=.5*(torch.log(s)+target.square()/s).mean().item(),rank14=(covered/truth.sum(1).clamp_min(1e-12)).mean().item(),
                     pearson=corr.mean().item(),mean_pred=p.mean().item(),mean_true=target.mean().item())
            # Fixed bins for portable reliability diagrams, aggregated by video.
            for k,(lo,hi) in enumerate(zip([0,.04,.08,.12,.16],[.04,.08,.12,.16,float("inf")])):
                b=(p>=lo)&(p<hi)
                row[f"n{k}"]=int(b.sum())
                row[f"pred{k}"]=float((p*b).sum())
                row[f"true{k}"]=float((target*b).sum())
            rows.append(row)
    return rows


def contrasts(rows,part):
    rng=np.random.default_rng(20261126)
    summary=[]
    for task in TASKS:
        for metric in ("mse","nll","rank14","pearson"):
            values={arm:np.array([r[metric] for r in rows if r["task"]==task and r["arm"]==arm]) for arm in ARMS}
            ix=rng.integers(0,len(values["base"]),(4000,len(values["base"])))
            for a,b in (("update","base"),("spread","update"),("spread","sigma")):
                d=values[a]-values[b]
                lo,hi=np.quantile(d[ix].mean(1),[.025,.975])
                summary.append(dict(split=part,task=task,metric=metric,a=a,b=b,n=len(d),
                    avg=values[a].mean(),ref=values[b].mean(),delta=d.mean(),lo=lo,hi=hi,
                    wins=int((d<0 if metric in ("mse","nll") else d>0).sum())))
    return summary

def main(out,data):
    from .rb_multi_run import (configure,environment,read_json,atomic_json,digest,bind,table,
                               PREFIX,Cohort,SEAL,TestBank,JOB,checked,TAIL,sha256)
    from .recon_bank import item
    from .rb_long import joined
    from .predict_report import report_bundle
    start=perf_counter()
    device=configure(True,4)
    atomic_json(out/"device.json",environment(device))
    c=Cohort(out,data)
    tail=out.parent/f"{PREFIX}tail-{TAIL}"
    source,records,receipt=checked(tail)
    if source["seal"]!=c.meta["seal"] or source["cap"]!=64 or len(records)!=1024:
        raise ValueError("train identity")
    bank=TestBank(out,data)
    if set(bank.names)&set(c.names["dev"]+c.names["eval"]):raise ValueError("test overlap")
    lock=dict(revision=(out/"revision.txt").read_text().strip(),cohort=SEAL,tail=receipt,
              test=JOB,index=bank.run["index"],arms=ARMS,ends=ENDS,penalties=ALPHAS,
              targets=TASKS,selection="dev100 unbounded raw moments, separate MSE per target")
    bind(out,lock)
    sig=digest(lock)
    def training(i):
        path=tail/"tail"/f"{i:04}.npz"
        root,index=c.prior[:2]
        if (sha256(path)!=records[i]["sha"] or
            read_json(path.with_suffix(".json"))["source"]!=digest([source,index["train"][i]])):
            raise ValueError("training tail")
        with np.load(path,allow_pickle=False) as f:
            return joined(item(root,index,"train",i),f)
    def moment(part,n,fetch):
        values=[]
        for left in range(0,n,16):
            p=out/f"{part}-{left}.json"
            if not p.exists():
                g=sum(grams(fetch(i),device) for i in range(left,min(left+16,n)))
                atomic_json(p,dict(signature=sig,value=g.tolist()))
            v=read_json(p)
            if sig!=v["signature"]:raise ValueError("stale moments")
            values.append(np.asarray(v["value"]))
            if left%128==0:print("MOMENTS",part,left,round(perf_counter()-start,1),flush=True)
        return sum(values)/n
    train=moment("train",1024,training)
    dev=moment("dev",100,lambda i:c.case(i,"dev"))
    models={key:choose(g,h) for key,g,h in zip(TASKS,train,dev)}
    atomic_json(out/"predictors.json",models)
    summary=[]
    for part,n,total in (("val",400,67996),("test",500,88167)):
        rows=[]
        for i in range(n):
            p=out/part/f"{i:03}.json"
            sign=digest([sig,models,part,i])
            if not p.exists():
                a=c.case(i) if part=="val" else bank.case(i)[0]
                rows_i=evaluate(a,device,models)
                atomic_json(p,dict(signature=sign,rows=rows_i))
            saved=read_json(p)
            if saved["signature"]!=sign:raise ValueError("stale scores")
            rows.extend(dict(case=i,**r) for r in saved["rows"])
            if i<2 or (i+1)%50==0:print("RISK",part,i+1,round(perf_counter()-start,1),flush=True)
        for task in TASKS:
            for arm in ARMS:
                v=[r for r in rows if r["task"]==task and r["arm"]==arm]
                if len(v)!=n or sum(r["frames"] for r in v)!=total-n:raise ValueError("coverage")
                if any(sum(r[f"n{k}"] for k in range(5))!=r["pixels"] for r in v):raise ValueError("bins")
        table(out/(part+".csv"),rows)
        summary.extend(contrasts(rows,part))
    table(out/"contrasts.csv",summary)
    atomic_json(out/"run.json",dict(wall_s=perf_counter()-start,full_val=400,full_test=500))
    report_bundle(out,["model_run.json","device.json","run.json","predictors.json","val.csv","test.csv","contrasts.csv"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("RISK_OK",len(summary),flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
