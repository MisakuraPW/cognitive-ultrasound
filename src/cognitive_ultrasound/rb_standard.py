"""A6000 sparse-stream-v1. Frozen checkpoints only. No cached cold image or state."""
import sys,csv,gc
from pathlib import Path
import torch
import numpy as np
from .rb_dual_time import (cohort,configure,environment,read_json,atomic_json,table,digest,load,
    sha256,bind,PREFIX,video,raw,fingerprint,frozen,Dual,tick,OnlineDual,archive,
    samples,err,summarize,report_bundle)
from .rb_live import Reader
from .rb_feedback import Feedback
from .rb_legacy import Legacy,Multi,Lag
from .rb_test import LOCKED
from .rb_online import WEIGHTS,Strategy
from .hset_report import chosen
from .rb_policy_time import PolicyStream,POLICIES
from .rb_rank import Rank
from .rb_cold import Analytic
from .rb_testbank import evaluate

REGISTRY=dict(POLICIES)
for seed,ids in [(811,[2027013,2027014,2027055,2027065,2027067,2027070,2027072]),
                 (2718,[2027016,2027017,2027064,2027066,2027069,2027071,2027073])]:
    REGISTRY["read"+str(seed)]=[(a,seed,j) for a,j in zip("b1 bs b2 b2i b2d b2u bset".split(),ids)]
    REGISTRY["read"+str(seed)]+=[(a,s,j) for (a,s),(j,_) in LOCKED.items() if seed==s]
REGISTRY.update(
    multi=[(a,s,j) for s,js in [(811,[2027510,2027513,2027517,2027521]),(2718,[2027525,2027529,2027531,2027532])]
           for a,j in zip(("w","fm","hist","corr"),js)],
    extend=[("bfmem",811,2027969),("bwmem",811,2027972),("bfmem",2718,2027973),("bwmem",2718,2027974)],
    dual=[(a,s,2030616+i*3+k) for i,s in enumerate((811,2718)) for k,a in enumerate(("carry","predict","w"))],
    refine=[("lag0",811,2027093)]+[(a,811,2029457+i) for i,a in enumerate(("w","fm","joint","plain"))])
MEASURES=("all_psnr","all_ssim","all_mae","all_unobserved_mae","all_temporal_mae",
          "warm_psnr","cold_psnr","lag1_psnr","lag1_ssim","common_psnr","tail_psnr")


def attach(root,j,model,expected=None):
    p,=root.glob(PREFIX+"*-"+str(j))
    rec=read_json(p/"complete.json")["members"]
    sel=read_json(p/"selected.json")
    cfg=read_json(p/"model_run.json")
    if (any(sha256(p/k)!=rec[k] for k in ("model_run.json","selected.json")) or
        digest(cfg)!=sel["signature"] or sha256(p/sel["file"])!=sel["sha"] or
        (expected is not None and sel["sha"]!=expected)):raise ValueError(("source",j))
    model.load_state_dict(load(p/sel["file"]))
    return dict(job=j,sha=sel["sha"],epoch=sel["epoch"],signature=sel["signature"])


def reader_for(root,group,a,s,j):
    if group=="refine":
        anchor="bwmem" if a=="w" else "bfmem"
        net=Reader(anchor)
        job,key=LOCKED.get((anchor,811),(2017792,WEIGHTS["reader.pt"]))
        base=attach(root,job,net,key)
        head=Lag(0) if a=="lag0" else Feedback(a)
        return Legacy(net,head),[base,attach(root,j,head)]
    if group=="dual":
        net=Dual(a)
        return net,[attach(root,j,net)]
    net=Multi(a) if group=="multi" else Reader(a)
    key=LOCKED.get((a,s),(None,None))[1] if group.startswith("read") else None
    return Legacy(net),[attach(root,j,net,key)]


def modes_for(reader):
    return ("now","late") if getattr(reader,"supports_delay",True) else ("now",)


def trace(buf):
    def audit(z,s):
        buf.append([x.clone() for x in (z,s.h) if x is not None])
    return audit


def check_eager(api,x,n,late,eager):
    a,b=[],[]
    m,y,u,*_=samples(api,x,n,late,trace(a))
    mask,v,w,*_=samples(eager,x,n,late,trace(b))
    np.testing.assert_array_equal(m,mask)
    if not torch.equal(y,v):raise ValueError("eager immediate")
    return max([err(u,w) if late else 0.]+[err(torch.cat(p),torch.cat(q)) for p,q in zip(zip(*a),zip(*b))])


def case(api,x,n,i,ref,modes,eager=None,keep_actions=False):
    proof=None if eager is None else check_eager(api,x,n,"late" in modes,eager)
    rows,times=[],{}
    truth=x.cpu().numpy()
    previous=None
    for mode in modes[::1 if i%2==0 else -1]:
        mask,y,u,dt,wall=samples(api,x,n,mode=="late")
        if ref is not None and (int(ref["case"])!=i or len(x)!=int(ref["frames"]) or
               raw(mask)!=ref["mask"]):raise ValueError(("archived trajectory",i))
        cfg=getattr(api,"cfg",{})
        if "bits" in cfg:
            receipt=read_json(cfg["bits"]/f"{i:03}.json")
            if np.packbits(mask,axis=1).tobytes().hex()!=receipt["bits"][api.r]:
                raise ValueError(("prior policy changed",api.r,i))
        if previous is not None and (not np.array_equal(previous[0],mask) or
                not torch.equal(previous[1],y)):raise ValueError("feedback")
        previous=mask,y
        display=(u if u is not None else y).cpu().numpy().copy()
        if getattr(api.reader,"instant",False):
            display[-1]=api.s.raw[0].cpu().numpy()
        metrics=evaluate(truth,display,mask,display[0])
        if "quality" in cfg:
            prior=cfg["quality"][i]
            if int(prior["case"])!=i or prior["mask"]!=raw(mask[0]) or abs(
                    metrics["all_psnr"]-float(prior["all_psnr"]))>1e-5:raise ValueError("cold replay")
        times[mode]=dict(dt=dt.tolist(),wall=wall)
        rows.append(dict(case=i,mode=mode,wait_frames=int(u is not None),mask=raw(mask),wall_s=wall,
                         cold_ms=dt[0,1],first_warm_ms=dt[1,1],decision_ms=dt[2:,0].mean(),
                         steady_ms=dt[2:,1].mean(),eager_error=proof,**metrics))
    result=dict(rows=rows,times=times)
    if keep_actions:result["bits"]=np.packbits(mask,axis=1).tobytes().hex()
    return result


def aggregate(cases,modes,adaptive,identity):
    rows=[r for v in cases for r in v["rows"]]
    summary=summarize(cases,adaptive,modes)
    report=[]
    for mode in modes:
        records=sorted([r for r in rows if r["mode"]==mode],key=lambda r:r["case"])
        if ([r["case"] for r in records]!=list(range(500)) or sum(r["frames"] for r in records)!=88167 or
            any(r["lines"]!=14 or r["projection"] or r["frames"]!=len(v["times"][mode]["dt"])
                for r,v in zip(records,cases))):raise ValueError("incomplete stream")
        q={k:np.mean([r[k] for r in records]) for k in MEASURES}
        for r in summary:
            if r["mode"]!=mode:continue
            q["fps"]=r["fps"]
            for field in ("mean","p50","p95","p99","maximum"):
                q[r["metric"]+("" if field=="mean" else "_"+field)]=r[field]
        if not np.isfinite(list(q.values())).all():raise ValueError("invalid")
        report.append(dict(**identity,mode=mode,wait_frames=int(mode=="late"),cases=500,frames=88167,
                           action_digest=digest([r["mask"] for r in records]),**q))
    return rows,summary,report


def policy(root,group,item,d):
    a,s,j=item
    noflow=a=="jump_self"
    cfg=dict(group=group,rule=a)
    models,hashes=frozen(root,"jumpf" if group=="direct" else "jumpw" if noflow else "spreadf" if group=="cover" and
                          a in ("update","spread","mixed") else "scoref",d)
    if models and len(models)==4:
        cfg["coef"]=models[3]
        models=models[:3]
    if noflow:
        reader=Reader("bwmem")
        refs=[attach(root,2017789,reader,LOCKED["bwmem",811][1])]
        reader=Legacy(reader)
    else:
        net=Reader("bfmem")
        refs=[attach(root,2017792,net,WEIGHTS["reader.pt"])]
        head=None
        if group!="cold":
            head=Feedback("plain")
            refs.append(attach(root,2029460,head))
        reader=Legacy(net,head)
    if group=="direct":
        p=root/f"flow-student-belief-hset-{a}-{j}"
        sel=chosen(p)
        cfg0=read_json(p/"model_run.json")
        rec=read_json(p/"complete.json")
        expected={1977238:"9f6f1461e6ce3f0cabeeb436481af2960004e4b86d1c1ad4ea3a7ef294c97b7f",
                  1977236:"a2709bdb26ebe19cc23a45a2b81e148fdfdc7dd9cdede05e5050e3c30ae74bf3"}
        if (cfg0["arm"]!=a or cfg0["seed"]!=s or cfg0["f0"]!=hashes["f0.pt"]
            or sel["weights"]!=expected[j] or "score.pt" in hashes
            or any(sha256(p/k)!=rec["members"][k] for k in ("model_run.json","selected.json"))):
            raise ValueError("direct policy receipt")
        head=Strategy(a)
        head.load_state_dict(load(p/"selected.pt"),strict=True)
        models=(*models[:2],head.to(d).eval().requires_grad_(False))
        hashes["selector"]=sel["weights"]
        refs.append(dict(job=j,sha=sel["weights"],epoch=sel["epoch"],signature=sel["run"]))
    if a in ("belief","geom"):
        rank=Rank(a)
        refs.append(attach(root,j,rank))
        cfg["rank"]=rank.to(d).eval().requires_grad_(False)
    if group in ("density","gaps","ages","cover","cold"):
        src,=root.glob(PREFIX+"*-"+str(j))
        hashes["policy_archive"]=archive(src)
        if group=="cold":
            p=src/"statistics.npz"
            hashes["fit"]=sha256(p)
            if hashes["fit"]!="34bf0cc002e9f055c260de24d0ba22c8dd0d894758255b230c2d279fa2ce58c6":
                raise ValueError("analytic fit")
            with np.load(p,allow_pickle=False) as fit:cfg["analytic"]=Analytic((fit["mu"],fit["cov"]),d)
            with (src/"test.csv").open(encoding="utf-8-sig") as f:
                cfg["quality"]=[r for r in csv.DictReader(f) if r["mode"]=="grid" and r["method"]==a]
        if group in ("ages","gaps","cover"):
            cfg["bits"]=src/"test"
            if group!="cover":
                sel=read_json(src/"selected.json")
                if sel["signature"]!=digest(read_json(src/"model_run.json")):raise ValueError("dev choice")
                if group=="ages":cfg["strength"]=hashes["strength"]=sel["params"][a]
                else:cfg["beta"]=hashes["beta"]=0. if a=="local8" else sel["beta"]
        if group=="density":
            weights=read_json(src/"static.json")
            if weights["lock"]!=digest(read_json(src/"model_run.json")):raise ValueError("static")
            cfg["static"]=torch.tensor([weights["weights"]],device=d,dtype=torch.float32)
    reader.to(d).eval().requires_grad_(False)
    return PolicyStream,(cfg,models,reader,d),hashes,refs,False


def build(root,group,item,d):
    if group in POLICIES:return policy(root,group,item,d)
    a,s,j=item
    models,hashes=frozen(root,"scoref",d)
    reader,source=reader_for(root,group,a,s,j)
    reader.to(d).eval().requires_grad_(False)
    return OnlineDual,("scoref",models,reader,d),hashes,source,True


@torch.no_grad()
def run(out,group,item,names,refs,data,d):
    a,s,j=item
    folder=out/f"{a}-{s}"
    folder.mkdir(exist_ok=True)
    t=tick(d)
    cls,args,hashes,source,score=build(out.parent,group,item,d)
    modes=modes_for(args[2])
    loaded=tick(d)-t
    lock=dict(group=group,arm=a,seed=s,source=source,weights=hashes,protocol=sha256(out/"model_run.json"),
              modes=list(modes),delay_applicable="late" in modes,score_match=score)
    bind(folder,lock)
    if (folder/"complete.json").exists():
        archive(folder)
        return read_json(folder/"run.json")["standard"]
    api=cls(*args)
    eager=cls(*args,graph=False)
    t=tick(d)
    samples(api,torch.zeros(12,112,112,device=d),"warm","late" in modes)
    setup=dict(load_s=loaded,capture_s=api.capture_s,warmup_s=tick(d)-t)
    atomic_json(folder/"startup.json",setup)
    cases=[]
    for i,n in enumerate(names):
        path=folder/"cases"/f"{i:03}.json"
        sig=digest([lock,i,n])
        if not path.exists():
            result=case(api,video(data,"test",n,d),n,i,refs[i] if score else None,modes,eager if i<2 else None)
            atomic_json(path,dict(sig=sig,**result))
        v=read_json(path)
        if v["sig"]!=sig:raise ValueError("case lock")
        cases.append(v)
        if i<2 or (i+1)%50==0:print("STANDARD",group,a,s,i+1,round(tick(d)-t,1),flush=True)
    rows,summary,report=aggregate(cases,modes,(9,8) if group=="density" and a!="jump" else api.adaptive,dict(group=group,arm=a,seed=s,source=j,
        device=torch.cuda.get_device_name(),precision="FP32",protocol="sparse-stream-v1",cold_cache=False,
        **setup))
    table(folder/"summary.csv",summary)
    table(folder/"cases.csv",rows)
    atomic_json(folder/"run.json",dict(standard=report))
    report_bundle(folder,["model_run.json","run.json","startup.json","summary.csv","cases.csv"])
    atomic_json(folder/"complete.json",read_json(folder/"analysis_receipt.json"))
    return report


def main(out,data,group):
    recovery=group=="classicfix"
    if recovery:group="classic"
    items=REGISTRY[group]
    if recovery:
        items=items[5:]
        if [a for a,s,j in items]!=["geom","belief","jump_self"]:raise ValueError("recovery list")
    d=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    identity,groups=cohort()
    names=groups["test"]
    prior=out.parent/(PREFIX+"online-2032220")
    proof=archive(prior)
    if read_json(prior/"model_run.json")["test"]!=digest(names):raise ValueError("order")
    with (prior/"cases.csv").open(encoding="utf-8-sig") as stream:
        refs=[r for r in csv.DictReader(stream) if r["mode"]=="immediate"]
    if len(refs)!=500 or sum(int(r["frames"]) for r in refs)!=88167:raise ValueError("reference")
    atomic_json(out/"device.json",environment(d))
    bind(out,dict(protocol="sparse-stream-v1",revision=(out/"revision.txt").read_text().strip(),
        group=group,items=[list(x) for x in items],test=digest(names),cohort=identity,reference=proof,
        reuse_classic=2036698 if recovery else None,
        inputs=digest([fingerprint(data/"test"/n) for n in names]),card=torch.cuda.get_device_name(),
        cold_cache=False,precision="FP32",budget=14,decision="host mask and indices",inputs_resident=True,
        outputs_resident=True,scan_wait="not measured",steady="t>=2",first_and_last="instant"))
    allrows=[]
    files=["model_run.json","device.json","standard.csv","run.json"]
    for item in items:
        allrows.extend(run(out,group,item,names,refs,data,d))
        folder=f"{item[0]}-{item[1]}/"
        files.extend(folder+k for k in ("complete.json","cases.csv","model_run.json","summary.csv","startup.json"))
        table(out/"standard.csv",allrows)
        gc.collect()
        torch.cuda.empty_cache()
    atomic_json(out/"run.json",dict(arms=len(items),modes=len(allrows),cases=500,frames=88167))
    report_bundle(out,files)
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("STANDARD_OK",group,len(allrows),flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
