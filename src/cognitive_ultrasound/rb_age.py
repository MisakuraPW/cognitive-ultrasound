"""Persistent exact line ages in the frozen score policy. No forced schedule."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import torch
from .hset import select,packed
from .rb_cover_run import (rollout,assets,evaluate,raw,setup,bind,table,read_json,
    atomic_json,digest,report_bundle,TestBank,fingerprint,frames_for)
from .hybrid_contract import truth

STRENGTH=(.125,.5,2.)
RULES=("score","long","local","short")


def reward(age,kind):
    if kind=="short":age=age.clamp_max(8)
    def g(a):return a.square()/(8*(a+8))
    if kind=="local":
        padded=torch.cat((age[:,:1],age,age[:,-1:]),1)
        return .5*(g(age)+g(padded.unfold(1,3,1).amin(-1)))
    if kind not in ("long","short","score"):raise ValueError(kind)
    return g(age)


def plan(base,pair,age,kind,strength):
    bonus=reward(age,kind)*base.std(1,unbiased=False,keepdim=True).clamp_min(1.e-6)*strength
    return select(base+bonus,pair)


class AgeHead:
    def __init__(self,head,kind,strength):
        self.head=head
        self.kind=kind
        self.strength=strength
        self.age=None
        self.probes=[]

    def measured(self,m):
        if self.age is None:self.age=torch.zeros_like(m,dtype=torch.float32)
        self.age=torch.where(m,0.,self.age+1)

    def plan(self,net,z):
        # The first plan call is after the locked, actually observed cold grid.
        if self.age is None:self.measured((torch.arange(112,device=z.device)%8==0)[None])
        rawscore=net.scores(packed(net,z))
        base,pair=self.head.selector(z,rawscore)
        if self.kind=="score":self.probes.append((rawscore,base))
        m,order=plan(base,pair,self.age,self.kind,self.strength)
        return m,(base,pair,order)

    def assimilate(self,net,z,y,m,noise,p):
        self.measured(m)
        return self.head.assimilate(net,z,y,m,noise,p)


def scan(nets,flow,late,name,x,kind,strength):
    net,head,reader=nets
    h=AgeHead(head,kind,strength)
    y,u,m,cost=rollout((net,h,reader),flow,late,None,name,x,"score")
    if h.probes:
        for label,v in zip(("belief","base"),zip(*h.probes)):
            scores=torch.cat(v).cpu().numpy()
            pick=np.argsort(-scores,axis=1,kind="stable")[:,:14]
            for area,ix in areas():
                cost[area+"_"+label]=scores[:,ix].mean()
                cost[area+"_"+label+"_top14"]=ix[pick].sum(1).mean()
    return y,u,m,cost


def areas():
    j=np.arange(112)
    dist=np.minimum(j,111-j)
    return (("edge",dist==0),("side",(dist>0)&(dist<8)),("core",dist>=8))


def audit_area(stats,x,y,u,m):
    t=np.arange(len(m))[:,None]
    age=t-np.maximum.accumulate(np.where(m,t,-1),0)
    for key,ix in areas():
        stats[key+"_never"]=int((~m[:,ix].any(0)).sum())
        stats[key+"_age16"]=(age[:,ix]>=16).mean()
        stats[key+"_selected"]=m[1:,ix].sum(1).mean()
        for tag,p,sl in (("now",y,slice(1,None)),("late",u,slice(1,-1))):
            e=np.abs(p[sl]-x[sl]).mean(1)
            ok=(~m[sl])&ix[None]
            stats[key+"_"+tag+"_n"]=int(ok.sum())
            stats[key+"_"+tag+"_sum"]=float(e[ok].sum(dtype=np.float64))
    for size in (8,16,32):
        if len(m)>=size:
            stats[f"missing{size}"]=(~np.lib.stride_tricks.sliding_window_view(m,size,axis=0).any(-1)).sum(1).mean()



def gaps(m):
    t=np.arange(len(m))[:,None]
    age=t-np.maximum.accumulate(np.where(m,t,-1),0)
    # Include both censored ends. Adjacent observations have zero intervening frames.
    lengths=np.concatenate([np.diff(np.r_[-1,np.flatnonzero(col),len(m)])-1 for col in m.T])
    if lengths.max()!=age.max() or lengths.sum()!=98*len(m):raise ValueError("gap accounting")
    return dict(never=int((~m.any(0)).sum()),gap95=np.quantile(lengths,.95),
                longest=int(lengths.max()),adjacent=(m[1:,1:]&m[1:,:-1]).sum(1).mean(),
                **{f"age{k}":float((age>=k).mean()) for k in (8,16,32)})


def development(group,out,lock,data,nets,flow,late,d):
    allrows=[]
    for i,name in enumerate(group.names["dev"]):
        src=group.meta["files"][name]
        sig=digest([lock,i,name,src])
        path=out/"dev"/f"{i:03}.json"
        if not path.exists():
            if fingerprint(data/"val"/name)!=src:raise ValueError("dev")
            x=torch.as_tensor(truth(data,"development",name,64)[...,0],device=d)
            rows=[]
            for kind,lam in [("score",0.)]+[(k,l) for k in ("long","local") for l in STRENGTH]:
                y,u,m,_=scan(nets,flow,late,name,x,kind,lam)
                if i==0 and kind=="score":
                    original=rollout(nets,flow,late,None,name,x,"score")
                    for a,b in zip((y,u,m),original[:3]):np.testing.assert_array_equal(a,b)
                def quality(v):
                    err=(v[1:-1]-x[1:-1].cpu().numpy()).astype(np.float64)
                    return float((10*np.log10(4/np.maximum(1e-12,(err**2).mean((1,2))))).mean())
                now,future=quality(y),quality(u)
                rows.append(dict(case=i,rule=kind,strength=lam,now=now,late=future,
                                 utility=(now+future)/2,**gaps(m)))
            atomic_json(path,dict(signature=sig,rows=rows))
        v=read_json(path)
        if v["signature"]!=sig:raise ValueError("dev signature")
        allrows.extend(v["rows"])
        if i<2 or (i+1)%10==0:print("AGE_DEV",i+1,flush=True)
    table(out/"dev.csv",allrows)
    return choose(allrows)


def choose(rows):
    result={"score":0.}
    summary=[]
    for kind in ("score","long","local"):
        group=[]
        for lam in ((0.,) if kind=="score" else STRENGTH):
            v=[r for r in rows if r["rule"]==kind and r["strength"]==lam]
            if [r["case"] for r in v]!=list(range(100)):raise ValueError("dev coverage")
            group.append(dict(rule=kind,strength=lam,**{k:float(np.mean([r[k] for r in v]))
                              for k in ("now","late","utility","age16","longest")}))
        summary.extend(group)
        best=max(r["utility"] for r in group)
        eligible=[r for r in group if r["utility"]>=best-.005]
        result[kind]=min(eligible,key=lambda r:(r["age16"],r["longest"],r["strength"]))["strength"]
    result["short"]=result["long"]
    return result,summary


def inspect(group,x,i,prior,rules=RULES):
    y0,u0,m0,_=group[rules[0]]
    free=~np.logical_or.reduce([v[2] for v in group.values()])
    rows=[]
    for rule in rules:
        y,u,m,cost=group[rule]
        np.testing.assert_array_equal(y[0],y0[0])
        np.testing.assert_array_equal(u[[0,-1]],y[[0,-1]])
        stats=dict(case=i,rule=rule,mask=raw(m),**evaluate(x,y,m,y[0]),**cost,**gaps(m))
        audit_area(stats,x,y,u,m)
        if rule=="score":
            if int(prior["case"])!=i or int(prior["frames"])!=len(x) or raw(m[0])!=prior["mask"]:
                raise ValueError("cold source")
            for k in ("all_psnr","all_ssim","warm_psnr","all_unobserved_mae"):
                if abs(float(prior[k])-stats[k])>1e-5:raise ValueError(k)
        stats.update({"late_"+k:v for k,v in evaluate(x,u,m,y[0]).items() if k.endswith(("psnr","ssim","mae","mse"))})
        stats.update(equal_mask=np.all(m[1:]==m0[1:],1).mean(),overlap=(m[1:]&m0[1:]).sum(1).mean())
        # Regional strata fixed by the reference history. Compare both on the same unobserved targets.
        t=np.arange(len(x))[:,None]
        age=t-np.maximum.accumulate(np.where(m0,t,-1),0)
        pad=np.pad(age,((0,0),(1,1)),constant_values=100000)
        neighbor=np.minimum(pad[:,:-2],pad[:,2:])<3
        eligible=(age>=8)&~m
        for tag,p,q,sl in (("now",y,y0,slice(1,None)),("late",u,u0,slice(1,-1))):
            e=np.abs(x-p).mean(1)
            b=np.abs(x-q).mean(1)
            pair=~(m|m0)
            stats[tag+"_joint_mae"]=float(e[sl][free[sl]].mean())
            stats[tag+"_free_mae"]=float(e[sl][pair[sl]].mean())
            stats[tag+"_ref_mae"]=float(b[sl][pair[sl]].mean())
            for region,take in (("near",eligible&neighbor),("isolated",eligible&~neighbor)):
                ok=take[sl]
                stats[tag+"_"+region+"_n"]=int(ok.sum())
                stats[tag+"_"+region+"_sum"]=float((e[sl]-b[sl])[ok].sum(dtype=np.float64))
            mse=((p[sl]-x[sl])**2).mean((1,2))
            psnr=10*np.log10(4/np.maximum(mse,1e-12))
            width=min(len(psnr),16)
            stats[tag+"_worst16"]=float(np.convolve(psnr,np.ones(width)/width,"valid").min())
        rows.append(stats)
    return rows


def summarize(rows,part):
    arms={k:[r for r in rows if r["rule"]==k] for k in RULES}
    rng=np.random.default_rng(20261126)
    n=len(arms["score"])
    ix=rng.integers(0,n,(4000,n))
    def vec(a,k):return np.asarray([s[k] for s in arms[a]])
    summary=[]
    differences=[]
    for a in RULES:
        summary.append(dict(split=part,rule=a,n=n,worst=vec(a,"longest").max(),
             any_never=int((vec(a,"never")>0).sum()),
             **{k:np.mean([q[k] for q in arms[a] if k in q]) for k in ("missing8","missing16","missing32")},
             **{k:vec(a,k).mean() for k in ("all_psnr","all_ssim","all_unobserved_mae","all_temporal_mae",
                "late_all_psnr","late_all_ssim","late_lag1_psnr","late_lag1_unobserved_mae","late_all_temporal_mae",
                "tail_psnr","late_tail_psnr","now_worst16","late_worst16","now_joint_mae","late_joint_mae",
                "age_mean","age8","age16","age32","never","longest","gap95","blind3","adjacent",
                "overlap","equal_mask","serial_ms","decision_ms","correction_ms")}))
    for a,b in (("long","score"),("local","score"),("short","score"),("long","short"),("local","long")):
        for k in ("all_psnr","all_ssim","all_unobserved_mae","late_all_psnr","late_lag1_psnr","late_lag1_ssim",
                  "late_lag1_unobserved_mae","now_joint_mae","late_joint_mae","now_worst16","late_worst16",
                  "age16","age32","never","longest","blind3"):
            v=vec(a,k)-vec(b,k)
            lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
            differences.append(dict(split=part,a=a,b=b,metric=k,delta=v.mean(),lo=lo,hi=hi,
                 positive=int((v>0).sum()),p05=np.quantile(v,.05),bottom10=np.sort(v)[:n//10].mean()))
    return summary,differences


def main(out,data):
    start=perf_counter()
    d,g,nets,lock=setup(out,data,"age")
    flow,late,_,sources,old=assets(out,d)
    lock.update(rules=RULES,first="phase0 ColdFlow4",sources=sources,grid=STRENGTH,
        development="100 x <=64, same targets 1..N-2, PSNR mean, 0.005 tie then age16, max, strength",
        timing="resident single-video, current serial excludes optional lag, wall includes both")
    bind(out,lock)
    params,dev=development(g,out,lock,data,nets,flow,late,d)
    sel=dict(signature=digest(lock),params=params,means=dev)
    if (out/"selected.json").exists() and read_json(out/"selected.json")!=sel:raise ValueError("reselection")
    atomic_json(out/"selected.json",sel)
    print("AGE_LOCK",params,flush=True)
    bank=TestBank(out,data)
    summary=[]
    diffs=[]
    regions=[]
    edges=[]
    for part,n,count in (("val",400,67996),("test",500,88167)):
        rows=[]
        for i in range(n):
            name=bank.names[i] if part=="test" else g.names["eval"][i]
            src=bank.c["files"][name]["file"] if part=="test" else g.meta["files"][name]
            path=out/part/f"{i:03}.json"
            sig=digest([sel,part,i,name,src])
            if not path.exists():
                if fingerprint(data/part/name)!=src:raise ValueError("data")
                x=frames_for(data,part,name)[...,0]
                z=torch.as_tensor(x,device=d)
                order=RULES[i%4:]+RULES[:i%4]
                group={k:scan(nets,flow,late,name,z,k,params[k]) for k in order}
                stats=inspect(group,x,i,old[part][i])
                atomic_json(path,dict(signature=sig,rows=stats,
                    bits={k:np.packbits(v[2],axis=1).tobytes().hex() for k,v in group.items()}))
                del group,z
            item=read_json(path)
            if item["signature"]!=sig or [q["rule"] for q in item["rows"]]!=list(RULES):
                raise ValueError("resume")
            for q in item["rows"]:
                m=np.unpackbits(np.frombuffer(bytes.fromhex(item["bits"][q["rule"]]),np.uint8))
                m=m.reshape(q["frames"],112).astype(bool)
                if q["case"]!=i or raw(m)!=q["mask"] or not np.all(m.sum(1)==14):raise ValueError("actions")
            rows.extend(item["rows"])
            if i<2 or (i+1)%10==0:print("AGE",part,i+1,round(perf_counter()-start,1),flush=True)
        for rule in RULES:
            v=[r for r in rows if r["rule"]==rule]
            if len(v)!=n or sum(q["frames"] for q in v)!=count:raise ValueError("coverage")
            for area,ix in areas():
                def avg(k):return np.mean([q[area+"_"+k] for q in v])
                obs={k:avg(k) for k in ("belief","base","belief_top14","base_top14")} if rule=="score" else {}
                edges.append(dict(split=part,rule=rule,area=area,width=int(ix.sum()),
                    never=sum(q[area+"_never"] for q in v),age16=avg("age16"),selected=avg("selected"),
                    now=avg("now_sum")/avg("now_n"),late=avg("late_sum")/avg("late_n"),**obs))
            for tag in ("now_near","now_isolated","late_near","late_isolated"):
                total=sum(q[tag+"_n"] for q in v)
                regions.append(dict(split=part,rule=rule,region=tag,n=total,
                    delta=sum(q[tag+"_sum"] for q in v)/total if total else None))
        table(out/(part+".csv"),rows)
        u,v=summarize(rows,part)
        summary.extend(u)
        diffs.extend(v)
    table(out/"summary.csv",summary)
    table(out/"paired.csv",diffs)
    table(out/"regions.csv",regions)
    table(out/"edge.csv",edges)
    atomic_json(out/"run.json",dict(wall=perf_counter()-start))
    report_bundle(out,["model_run.json","device.json","dev.csv","selected.json","val.csv","test.csv",
                       "run.json","summary.csv","paired.csv","regions.csv","edge.csv"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("AGE_OK",len(summary),flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
