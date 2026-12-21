"""Long-horizon local age versus conditional three-frame coverage, frozen policies."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from .rb_age import (AgeHead,select,reward,packed,rollout,scan,inspect,setup,assets,
    TestBank,truth,fingerprint,frames_for,table,read_json,atomic_json,digest,bind,raw,report_bundle)
from .rb_testbank import PREFIX

ARMS=("local","blind","joint","local8")
GRID=(.5,2.,6.)
PAIRS=(("joint","local"),("joint","blind"),("local","local8"),
       ("blind","score"),("joint","score"),("local","score"))


def missing(age):
    # At t=1, all ages <=1. At t=2, both prior frames are known.
    gap=age>=2
    border=torch.ones_like(gap[:,:1])
    ext=torch.cat((border,gap,border),1)
    return ext[:,:-2]&gap&ext[:,2:]


def gain(gap):
    empty=torch.zeros_like(gap[:,:1])
    ext=torch.cat((empty,gap,empty),1).float()
    return (ext[:,:-2]+ext[:,1:-1]+ext[:,2:])/3


def plan(base,pair,age,kind,beta):
    if kind not in ARMS:raise ValueError(kind)
    scale=base.std(1,unbiased=False,keepdim=True).clamp_min(1e-6)
    scores=base
    if kind!="blind":
        a=age.clamp_max(8) if kind=="local8" else age
        scores=base+.5*scale*reward(a,"local")
    if beta==0:return select(scores,pair)
    gap=missing(age)
    used=torch.zeros_like(gap)
    order=[]
    col=torch.arange(112,device=base.device)
    batch=torch.arange(len(base),device=base.device)
    for _ in range(14):
        live=scores+beta*scale*gain(gap)
        j=live.masked_fill(used,-torch.inf).argmax(1)
        gap=gap&((col-j[:,None]).abs()>1)
        used[batch,j]=True
        scores=scores+pair[batch,j]
        order.append(j)
    return used,torch.stack(order,1)


class Head(AgeHead):
    def plan(self,net,z):
        if self.age is None:self.measured((torch.arange(112,device=z.device)%8==0)[None])
        base,pair=self.head.selector(z,net.scores(packed(net,z)))
        m,order=plan(base,pair,self.age,self.kind,self.strength)
        return m,(base,pair,order)


def run(nets,flow,late,name,x,kind,beta):
    net,head,reader=nets
    return rollout((net,Head(head,kind,beta),reader),flow,late,None,name,x,"score")


def choose(rows):
    result=[]
    for beta in (0.,*GRID):
        v=[r for r in rows if r["beta"]==beta]
        if [r["case"] for r in v]!=list(range(100)):raise ValueError("dev")
        result.append(dict(beta=beta,**{k:np.mean([r[k] for r in v]) for k in ("now","late","utility","blind3")}))
    best=max(r["utility"] for r in result[1:])
    eligible=[r for r in result[1:] if r["utility"]>=best-.005]
    return min(eligible,key=lambda r:(r["blind3"],r["beta"]))["beta"],result


def development(g,out,lock,data,nets,flow,late,d):
    rows=[]
    for i,n in enumerate(g.names["dev"]):
        src=g.meta["files"][n]
        sig=digest([lock,i,src])
        dest=out/"dev"/f"{i:03}.json"
        if not dest.exists():
            if fingerprint(data/"val"/n)!=src:raise ValueError("dev source")
            x=torch.as_tensor(truth(data,"development",n,64)[...,0],device=d)
            target=x[1:-1].cpu().numpy()
            def db(y):
                mse=np.square(y[1:-1]-target,dtype=np.float64).mean((1,2))
                return (10*np.log10(4/mse.clip(1e-12))).mean()
            record=[]
            for beta in (0.,*GRID):
                a=run(nets,flow,late,n,x,"joint",beta)
                if i==0 and beta==0:
                    ref=scan(nets,flow,late,n,x,"local",.5)
                    for u,v in zip(a[:3],ref[:3]):np.testing.assert_array_equal(u,v)
                now,back=db(a[0]),db(a[1])
                record.append(dict(case=i,beta=beta,now=now,late=back,utility=(now+back)/2,blind3=a[3]["blind3"]))
            atomic_json(dest,dict(sig=sig,rows=record))
        rec=read_json(dest)
        if sig!=rec["sig"]:raise ValueError("dev identity")
        rows.extend(rec["rows"])
        if i<2 or (i+1)%20==0:print("BLIND_DEV",i+1,flush=True)
    table(out/"dev.csv",rows)
    return choose(rows)


def summarize(rows,part):
    fields=("all_psnr","all_ssim","all_unobserved_mae","all_temporal_mae","tail_psnr",
            "late_all_psnr","late_all_ssim","late_all_unobserved_mae","late_all_temporal_mae",
            "late_lag1_psnr","late_tail_psnr","blind3","age16","age32","longest","never",
            "decision_ms","serial_ms","correction_ms")
    table_by={k:[u for u in rows if u["rule"]==k] for k in (*ARMS,"score")}
    n=len(table_by["local"])
    def v(arm,k):return np.asarray([r[k] for r in table_by[arm]],float)
    brief=[dict(split=part,rule=a,n=n,**{k:v(a,k).mean() for k in fields}) for a in table_by]
    boot=np.random.default_rng(811).integers(0,n,(5000,n))
    results=[]
    def add(a,b,k,d):
        if not np.isfinite(d).all():raise ValueError(k)
        lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
        results.append(dict(split=part,method=a,ref=b,metric=k,n=n,delta=d.mean(),lo=lo,hi=hi,
                            positive=int((d>0).sum()),p05=np.quantile(d,.05)))
    for k in fields[:16]:
        for a,b in PAIRS:add(a,b,k,v(a,k)-v(b,k))
        add("interaction","joint-local-blind+score",k,v("joint",k)-v("local",k)-v("blind",k)+v("score",k))
    for k in ("now_joint_mae","late_joint_mae"):
        for a,b in PAIRS[:3]:add(a,b,k,v(a,k)-v(b,k))
    return brief,results


def main(out,data):
    start=perf_counter()
    d,g,nets,lock=setup(out,data,"blind")
    flow,late,_,sources,_=assets(out,d)
    bank=TestBank(out,data)
    ref=out.parent/(PREFIX+"age-2032949")
    prev=read_json(ref/"model_run.json")
    old=read_json(ref/"selected.json")
    if (digest(prev)!=old["signature"] or old["params"]["local"]!=.5 or
        prev["sources"]!=sources or any(prev[k]!=lock[k] for k in ("cohort","score","f0","reader","seed"))):
        raise ValueError("age reference")
    lock.update(rules=ARMS,age=digest(old),sources=sources,age_weight=.5,grid=GRID,
        development="100 <=64, equal now and lag1 PSNR on 1..n-2, within .005 prefer less warm blind3",
        first="grid0 ColdFlow4",timing="single stream, excludes lag from serial; score timing from 2032949")
    bind(out,lock)
    beta,dev=development(g,out,lock,data,nets,flow,late,d)
    chosen=dict(signature=digest(lock),beta=beta,dev=dev)
    if (out/"selected.json").exists() and read_json(out/"selected.json")!=chosen:raise ValueError("changed beta")
    atomic_json(out/"selected.json",chosen)
    print("BLIND_LOCK",beta,flush=True)
    summary,pairs=[],[]
    for part,n,total in (("val",400,67996),("test",500,88167)):
        rows=[]
        for i in range(n):
            name=bank.names[i] if part=="test" else g.names["eval"][i]
            src=bank.c["files"][name]["file"] if part=="test" else g.meta["files"][name]
            dest=out/part/f"{i:03}.json"
            prior=read_json(ref/part/dest.name)
            if prior["signature"]!=digest([old,part,i,name,src]):raise ValueError("prior case")
            sig=digest([chosen,part,i,name,src,digest(prior)])
            if not dest.exists():
                if fingerprint(data/part/name)!=src:raise ValueError("source")
                x=frames_for(data,part,name)[...,0]
                z=torch.as_tensor(x,device=d)
                order=ARMS[i%4:]+ARMS[:i%4]
                a={k:run(nets,flow,late,name,z,k,beta if k in ("joint","blind") else 0.) for k in order}
                res=inspect(a,x,i,None,ARMS)
                bits={k:np.packbits(v[2],axis=1).tobytes().hex() for k,v in a.items()}
                old_rows={r["rule"]:r for r in prior["rows"]}
                if prior["bits"]["local"]!=bits["local"]:raise ValueError("local mask")
                for key in ("all_psnr","late_all_psnr","all_ssim","all_unobserved_mae"):
                    if abs(old_rows["local"][key]-res[0][key])>1.e-6:raise ValueError("anchor "+key)
                bits["score"]=prior["bits"]["score"]
                # The imported score has a different common support; omit all such columns.
                exclude=("_joint_mae","_free_mae","_ref_mae","_n","_sum")
                score={k:v for k,v in old_rows["score"].items() if not k.endswith(exclude)
                       and k not in ("equal_mask","overlap")}
                atomic_json(dest,dict(signature=sig,rows=[*res,score],bits=bits))
            receipt=read_json(dest)
            if receipt["signature"]!=sig or [r["rule"] for r in receipt["rows"]]!=[*ARMS,"score"]:
                raise ValueError("resume")
            for r in receipt["rows"]:
                m=np.unpackbits(np.frombuffer(bytes.fromhex(receipt["bits"][r["rule"]]),np.uint8))
                m=m.reshape(r["frames"],112).astype(bool)
                if (not (m.sum(1)==14).all() or raw(m)!=r["mask"] or r["case"]!=i
                    or r["projection"]!=0):raise ValueError("measurement")
            rows.extend(receipt["rows"])
            if i<2 or (i+1)%20==0:print("BLIND",part,i+1,round(perf_counter()-start,1),flush=True)
        if any(sum(r["frames"] for r in rows if r["rule"]==k)!=total for k in (*ARMS,"score")):
            raise ValueError("frame coverage")
        table(out/(part+".csv"),rows)
        a,b=summarize(rows,part)
        summary.extend(a)
        pairs.extend(b)
    table(out/"summary.csv",summary)
    table(out/"paired.csv",pairs)
    atomic_json(out/"run.json",dict(wall_s=perf_counter()-start,reference=2032949))
    report_bundle(out,["model_run.json","device.json","dev.csv","selected.json","val.csv","test.csv",
                       "run.json","summary.csv","paired.csv"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("BLIND_OK",beta,flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
