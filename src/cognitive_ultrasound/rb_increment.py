"""One frozen-input ablation per job, from shared swap labels to locked full streams."""
import csv,sys
from pathlib import Path
import torch
import numpy as np
from .rb_standard import (OnlineDual,table,bind,environment,atomic_json,read_json,digest,sha256,
    configure,case,aggregate,samples,tick,archive,raw,video,cohort,PREFIX,report_bundle,fingerprint,MEASURES)
from .rb_train import save,snapshot,restore,load
from .rb_swaps import SEED,K,components
from .rb_innovation import ARMS,Context,Increment
from .rb_choose import packed,coverage
from .rb_age import gaps
from .hset import select
from .fusion_engine import capture_select
from .student_protocol import archive_arrays

EPOCHS=8
BATCH=64
SWAP_REV="38850551842a3086b646d0184020cac5d1dfcca3"


class Stream(OnlineDual):
    def __init__(self,models,reader,extra,d,graph=True):
        self.extra=extra
        self.c=Context(d)
        super().__init__("scoref",models,reader,d,graph)

    def reset(self,key,delayed=False):
        super().reset(key,delayed)
        for t in (self.c.last,self.c.age,self.c.change,self.c.seen):t.zero_()

    def _select(self):
        scores=self.net.scores(packed(self.net,self.z))
        b,w=self.head.selector(self.z,scores)
        b,w=self.extra.adjust(b,w,scores,self.s,self.c)
        return capture_select(b,w) if self.graph else select(b,w)[0]

    @torch.no_grad()
    def receive(self,indices,samples):
        result=super().receive(indices,samples)
        self.c.observe(self.y,self.mask)
        return result


def dataset(root,lock,names,device):
    index=read_json(root/"index.json")
    if len(index)!=1024 or len(names)!=len(index):raise ValueError("training videos")
    fields={k:[] for k in ("x","r","order","cols","pos","gain")}
    for i,rec in enumerate(index):
        f=root/"train"/f"{i:04}.npz"
        if rec["source"]!=digest([lock,i,names[i]]) or sha256(f)!=rec["sha256"]:raise ValueError("label source")
        a=archive_arrays(f)
        if (len(a["pos"])!=rec["count"] or not np.all(a["gain"][:,0]==0)
                or not np.array_equal(a["cols"][:,0],a["order"][np.arange(len(a["pos"])),a["pos"]])):
            raise ValueError("swap identity")
        for k in fields:fields[k].append(a[k])
    return {k:torch.as_tensor(np.concatenate(v),device=device) for k,v in fields.items()}


def objective(net,train,ix):
    x,r,order,cols,pos,y=(train[k].index_select(0,ix) for k in ("x","r","order","cols","pos","gain"))
    u=net.sampled(x,r,order,cols,pos)
    # Zero residual is the original local policy. Learn relative utility at
    # the original greedy prefix, holding all 13 other lines fixed.
    target=.5*torch.tanh(y/.15)
    return torch.nn.functional.smooth_l1_loss(u[:,1:]-u[:,:1],target[:,1:],beta=.1)


@torch.no_grad()
def dev(api,devset,epoch,old):
    rows=[]
    for i,(n,x) in enumerate(devset):
        m,y,u,*_=samples(api,x,n,True)
        def q(v):
            mse=(v[1:-1]-x[1:-1]).double().square().mean((1,2))
            return float((10*torch.log10(4/mse.clamp_min(1.e-12))).mean())
        a,b=q(y),q(u)
        if epoch==0 and (int(old[i]["case"])!=i or abs(float(old[i]["now"])-a)>1e-5 or
                          abs(float(old[i]["late"])-b)>1e-5):raise ValueError(("local control",i))
        rows.append(dict(epoch=epoch,case=i,mask=raw(m),now=a,late=b,utility=(a+b)/2))
    return rows


def train(out,lock,api,source,age,groups,data,d):
    net=api.extra
    train=dataset(source,lock["label_run"],groups["train"],d)
    devset=[(n,video(data,"dev",n,d)) for n in groups["dev"]]
    with (age/"dev.csv").open(encoding="utf-8-sig") as f:
        old=[r for r in csv.DictReader(f) if r["rule"]=="local" and float(r["strength"])==.5]
    if len(old)!=100:raise ValueError("age dev")
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    path=out/"state.pt"
    sig=digest(lock)
    state=restore(path,net,opt,sig) if path.exists() else dict(signature=sig,curve=[],rows=[],best=-1e9)
    for e in range(len(state["curve"]),EPOCHS+1):
        t=tick(d)
        losses=[]
        if e:
            net.train()
            order=np.random.default_rng(SEED+e).permutation(len(train["x"]))
            for ix in torch.as_tensor(order,device=d).split(BATCH):
                opt.zero_grad(set_to_none=True)
                loss=objective(net,train,ix)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss.detach()))
        tr=tick(d)-t
        net.eval()
        rows=dev(api,devset,e,old)
        objective_dev=float(np.mean([r["utility"] for r in rows]))
        if not np.isfinite(objective_dev):raise ValueError("dev")
        if e and objective_dev>state["best"]:
            file=f"best-{e}.pt"
            save(out/file,net.state_dict())
            state.update(epoch=e,file=file,sha=sha256(out/file),best=float(objective_dev))
        state["curve"].append(dict(epoch=e,loss=float(np.mean(losses)) if e else None,
            utility=objective_dev,train_s=tr,dev_s=tick(d)-t-tr,
            changed=sum(r["mask"]!=p["mask"] for r,p in zip(rows,state["rows"][:100]))))
        state["rows"].extend(rows)
        snapshot(path,net,opt,state)
        table(out/"curve.csv",state["curve"])
        table(out/"dev.csv",state["rows"])
        print("INCREMENT_DEV",net.arm,e,objective_dev,flush=True)
    chosen={k:state[k] for k in ("file","sha","epoch","best","signature")}
    base=state["curve"][0]["utility"]
    atomic_json(out/"selected.json",dict(**chosen,reference=base,beats_reference=state["best"]>base))


def compare(record,anchor):
    mask=np.unpackbits(np.frombuffer(bytes.fromhex(record["bits"]),np.uint8)).reshape(-1,112).astype(bool)
    orig=np.unpackbits(np.frombuffer(bytes.fromhex(anchor["bits"]["local"]),np.uint8)).reshape(-1,112).astype(bool)
    prev,=[v for v in anchor["rows"] if v["rule"]=="local"]
    if (mask.shape!=orig.shape or raw(orig)!=prev["mask"] or not np.array_equal(mask[0],orig[0])
            or not (mask.sum(1)==14).all()):raise ValueError("control")
    stats=dict(**gaps(mask),**coverage(mask),overlap=(mask[1:]&orig[1:]).sum(1).mean(),
               equal_mask=np.all(mask[1:]==orig[1:],1).mean())
    for r in record["rows"]:
        if r["mask"]!=raw(mask) or prev["case"]!=r["case"]:raise ValueError("trace")
        r.update(stats)
        tag="late_" if r["mode"]=="late" else ""
        for k in (*MEASURES,"blind3","longest","age16","never"):
            r["delta_"+k]=r[k]-prev[tag+k if k in MEASURES else k]
    return record


def contrasts(cases,part):
    out=[]
    n=len(cases)
    rng=np.random.default_rng(811)
    ix=rng.integers(0,n,size=(4000,n))
    for mode in ("now","late"):
        rows=[r for v in cases for r in v["rows"] if r["mode"]==mode]
        if len(rows)!=n:raise ValueError("modes")
        for key in (*MEASURES,"blind3","longest","age16","never","equal_mask","overlap"):
            q=np.array([r[key] for r in rows])
            row=dict(split=part,mode=mode,n=n,metric=key,mean=q.mean())
            if "delta_"+key in rows[0]:
                dif=np.array([r["delta_"+key] for r in rows])
                lo,hi=np.quantile(dif[ix].mean(1),[.025,.975])
                row.update(delta=dif.mean(),lo=lo,hi=hi,positive=int((dif>0).sum()),p05=np.quantile(dif,.05))
            out.append(row)
    return out


def main(out,data,arm,j):
    d=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("GPU")
    atomic_json(out/"device.json",environment(d))
    start=tick(d)
    identity,groups=cohort()
    files={part:[fingerprint(data/("val" if part=="dev" else part)/name) for name in names]
           for part,names in groups.items()}
    source=out.parent/(PREFIX+f"swaps-{j}")
    ref=read_json(source/"model_run.json")
    rec=read_json(source/"complete.json")
    age=out.parent/(PREFIX+"age-2032949")
    control=archive(age)
    age_sel=read_json(age/"selected.json")
    t=tick(d)
    models,reader,hashes=components(out.parent,d)
    torch.manual_seed(SEED)
    net=Increment(arm).to(d).eval()
    loaded=tick(d)-t
    if (ref["weights"]!=hashes or ref["revision"]!=SWAP_REV or ref["identity"]!=identity or
        ref["files"]!=digest(files["train"]) or ref["train"]!=digest(groups["train"]) or
        rec!=dict(run=digest(ref),index=digest(read_json(source/"index.json"))) or
        age_sel["params"]["local"]!=.5):raise ValueError("sources")
    lock=dict(protocol="sparse-stream-v1",arm="inc-"+arm,source=j,revision=(out/"revision.txt").read_text().strip(),
        label_run=digest(ref),labels=rec,local=control,test=digest(groups["test"]),cohort=identity,
        groups=digest(groups),files=digest(files),precision="FP32",cold_cache=False,weights=hashes,
        seed=SEED,epochs=EPOCHS,batch=BATCH,parameters=sum(p.numel() for p in net.parameters()),
        selection="best trained dev100 mean immediate/lag1 on t=1..N-2; zero reported separately",
        timing="synchronized plan and readout, device resident",actions="local 0.5 + bounded residual")
    bind(out,lock)
    if not (out/"selected.json").exists():
        train(out,lock,Stream(models,reader,net,d),source,age,groups,data,d)
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock) or sha256(out/sel["file"])!=sel["sha"]:raise ValueError("choice")
    t=tick(d)
    net.load_state_dict(load(out/sel["file"]))
    net.eval().requires_grad_(False)
    loaded+=tick(d)-t
    api=Stream(models,reader,net,d)
    eager=Stream(models,reader,net,d,False)
    t=tick(d)
    samples(api,torch.zeros(10,112,112,device=d),"warm",True)
    startup=dict(load_s=loaded,capture_s=api.capture_s,warmup_s=tick(d)-t)
    atomic_json(out/"startup.json",startup)
    report=[]
    for part,total in (("val",67996),("test",88167)):
        cases=[]
        for i,name in enumerate(groups[part]):
            p=out/part/f"{i:03}.json"
            sig=digest([sel,part,name,i])
            if not p.exists():
                value=case(api,video(data,part,name,d),name,i,None,("now","late"),eager if i<2 else None,True)
                prior=read_json(age/part/f"{i:03}.json")
                if prior["signature"]!=digest([age_sel,part,i,name,files[part][i]]):raise ValueError("age identity")
                atomic_json(p,dict(sig=sig,**compare(value,prior)))
            r=read_json(p)
            if r["sig"]!=sig:raise ValueError("resume")
            cases.append(r)
            if i<2 or (i+1)%50==0:print("INCREMENT",arm,part,i+1,round(tick(d)-start,1),flush=True)
        if sum(c["rows"][0]["frames"] for c in cases)!=total:raise ValueError("coverage")
        report.extend(contrasts(cases,part))
        if part=="val":table(out/"val.csv",[r for c in cases for r in c["rows"]])
    rows,times,standard=aggregate(cases,("now","late"),False,dict(group="increment",arm=arm,seed=SEED,
        source=j,device=torch.cuda.get_device_name(),precision="FP32",cold_cache=False,**startup))
    table(out/"cases.csv",rows)
    table(out/"summary.csv",times)
    table(out/"paired.csv",report)
    table(out/"standard.csv",standard)
    atomic_json(out/"run.json",dict(seconds=tick(d)-start,selection=sel,standard=standard))
    report_bundle(out,["model_run.json","device.json","curve.csv","dev.csv","selected.json","startup.json",
        "val.csv","cases.csv","summary.csv","standard.csv","paired.csv","run.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("INCREMENT_OK",arm,500,88167,flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
