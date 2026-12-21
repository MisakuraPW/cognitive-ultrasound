"""Full-prefix, truncated-gradient training with one shared validation decision."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .rb_dual import Dual
from .rb_multi_run import (tensors,KEYS,configure,environment,load,digest,sha256,read_json,
    atomic_json,bind,table,PREFIX,raw,Cohort,SEAL,TestBank,JOB,training,checked,TAIL,
    save,snapshot,restore,tick,regions,evaluate,finish)

BATCH=8
BLOCK=8
LIMIT=36


def pack(group,device):
    lengths=torch.tensor([len(a["mask"]) for a in group],device=device)
    values=[torch.nn.utils.rnn.pad_sequence([a[k] for a in group],batch_first=True).to(device) for k in KEYS]
    return (*values,lengths)


def loss_block(net,batch,s,left,right):
    y,m,z,x,lens=batch
    # At a block boundary the first step still refines the previous target.
    # Complete videos end at their own length. Padding contributes no gradients.
    terms=[]
    for t in range(left,right):
        s,late,p,_=net(y[:,t],m[:,t],z[:,t],s)
        valid=(lens>t).float()
        def mse(pred,label):return (pred-label).square().mean((1,2))
        val=mse(s.image,x[:,t])*112/98
        if t:val=val+.10*mse(p,x[:,t])
        if t>=2:val=val+mse(late,x[:,t-1])*112/98
        terms.append(val*valid)
    count=(lens-left).clamp(0,right-left).sum()
    return torch.stack(terms).sum()/count.clamp_min(1),s.truncated(),count


@torch.no_grad()
def validate(net,dev,device):
    net.eval()
    scores=[]
    def db(a,b):return 10*torch.log10(4/(a-b).square().mean((1,2)).clamp_min(1e-12))
    for i in range(0,len(dev),BATCH):
        g=dev[i:i+BATCH]
        y,m,z,x,_=pack(g,device)
        s=None
        current,late=[],[]
        for t in range(y.shape[1]):
            s,u,_,_=net(y[:,t],m[:,t],z[:,t],s)
            if t:current.append(db(s.image,x[:,t]))
            if t>=2:late.append(db(u,x[:,t-1]))
        a,b=[torch.stack(v,1).cpu().numpy() for v in (current,late)]
        for j,item in enumerate(g):
            n=len(item["mask"])-2
            if n<1:raise ValueError("short dev")
            scores.append([float(a[j,:n].mean()),float(b[j,:n].mean())])
    if not np.isfinite(scores).all():raise ValueError("dev metrics")
    return scores


def fit(out,lock,device,net,train,dev):
    path=out/"state.pt"
    sig=digest(lock)
    opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=1e-4)
    st=restore(path,net,opt,sig) if path.exists() else dict(signature=sig,curve=[],scores=[],best=-1.e9,
        reference=-1.e9,bad=0,updates=0)
    total=sum(len(a["mask"]) for a in train)
    if len(train)!=1024 or len(dev)!=100 or max(len(a["mask"]) for a in train)>64:
        raise ValueError("split")
    for epoch in range(len(st["curve"])+1,LIMIT+1):
        if st["bad"]>=8:break
        t0=tick(device)
        net.train()
        plan=np.random.default_rng([lock["seed"],epoch]).permutation(len(train)).tolist()
        lr=float(1.e-5+9.5e-5*(1+np.cos(np.pi*(epoch-1)/(LIMIT-1))))
        for g in opt.param_groups:g["lr"]=lr
        actual=0
        net_loss=0.
        for i in range(0,len(plan),BATCH):
            batch=pack([train[k] for k in plan[i:i+BATCH]],device)
            s=None
            n=batch[0].shape[1]
            for j in range(0,n,BLOCK):
                opt.zero_grad(set_to_none=True)
                loss,s,count=loss_block(net,batch,s,j,min(j+BLOCK,n))
                if not torch.isfinite(loss):raise FloatingPointError("dual")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                frames=int(count)
                actual+=frames
                net_loss+=frames*loss.detach().item()
                st["updates"]+=1
            if i==0 or (i+BATCH)%256==0:print("DUAL_TRAIN",epoch,i+BATCH,actual,net_loss/actual,flush=True)
        if actual!=total:raise ValueError("prefix coverage")
        t1=tick(device)
        scores=validate(net,dev,device)
        now,late=np.mean(scores,0)
        val=float((now+late)/2)
        if val>st["reference"]+.005:
            st.update(reference=val,bad=0)
        else:st["bad"]+=1
        if val>st["best"]:
            st.update(epoch=epoch,best=val)
            save(out/f"best-{epoch}.pt",net.state_dict())
        st["scores"].append(scores)
        st["curve"].append(dict(epoch=epoch,train_s=t1-t0,dev_s=tick(device)-t1,
            dev=val,now=now,late=late,lr=lr,loss=net_loss/total,frames=actual,
            forecasts=actual-len(train),refinements=actual-2*len(train),plan=digest(plan),updates=st["updates"]))
        snapshot(path,net,opt,st)
        print("DUAL_DEV",epoch,now,late,st["bad"],flush=True)
    table(out/"curve.csv",st["curve"])
    table(out/"dev100.csv",[dict(epoch=e,case=i,now=v[0],late=v[1]) for e,g in enumerate(st["scores"],1)
                            for i,v in enumerate(g)])
    name=f"best-{st['epoch']}.pt"
    atomic_json(out/"selected.json",dict(signature=sig,epoch=st["epoch"],best=st["best"],file=name,
        sha=sha256(out/name),stop="patience" if st["bad"]>=8 else "budget",updates=st["updates"]))


@torch.no_grad()
def infer(net,a,device):
    y,m,z=[torch.as_tensor(a[k],device=device) for k in KEYS[:3]]
    s=None
    now,late,priors,dt=[],[],[],[]
    for t in range(len(y)):
        t0=tick(device)
        cur,_,p,extra=net(y[t:t+1],m[t:t+1],z[t:t+1],s,delayed=False)
        t1=tick(device)
        if t>=2:late.append(net.refine(s,cur,*extra))
        t2=tick(device)
        now.append(cur.image)
        priors.append(p)
        s=cur
        dt.append((t1-t0,t2-t1,t2-t0))
    late=[now[0],*late,now[-1]]
    return *(torch.cat(v).cpu().numpy() for v in (now,late,priors)),np.asarray(dt)*1000


def stats(a,cold,now,late,p,dt):
    x,m=a["label"],a["mask"]
    np.testing.assert_array_equal(late[[0,-1]],now[[0,-1]])
    first=cold["prediction"][...,0]
    row=dict(mask=raw(m),**evaluate(x,now,m,first),**regions(x,now,m))
    other=evaluate(x,late,m,first)
    row.update({"late_"+k:v for k,v in other.items() if k.endswith(("psnr","ssim","mae","mse"))})
    for name,u in (("prediction",p[1:]),("carry",now[:-1])):
        err=(u-x[1:]).astype(np.float64)**2
        row[name+"_mse"]=float(err.mean())
        row[name+"_measured_mse"]=float(err.transpose(0,2,1)[m[1:]].mean())
        row[name+"_missed_mse"]=float(err.transpose(0,2,1)[~m[1:]].mean())
    for k,v in enumerate(("steady","correction","dual")):
        row[v+"_ms"]=dt[2:,k].mean()
        row[v+"_p95"]=np.percentile(dt[2:,k],95)
        row[v+"_warm_s"]=dt[1:,k].sum()/1000
    row["first_ms"]=dt[0,0]
    row["first_warm_ms"]=dt[1,0]
    return row


def main(out,data,arm,seed):
    t0=perf_counter()
    device=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    atomic_json(out/"device.json",environment(device))
    torch.manual_seed(seed)
    net=Dual(arm).to(device)
    cohort=Cohort(out,data)
    tail=out.parent/f"{PREFIX}tail-{TAIL}"
    source,records,receipt=checked(tail)
    if source["seal"]!=cohort.meta["seal"] or source["cap"]!=64 or len(records)!=1024:raise ValueError("train")
    lock=dict(revision=(out/"revision.txt").read_text().strip(),seed=seed,arm=arm,
        parameters=sum(p.numel() for p in net.parameters()),prefix=64,truncate=BLOCK,aux=.1,
        batch=BATCH,patience=8,delta=.005,epochs=LIMIT,dev="equal current/lag1 t=1..N-2 PSNR dev100",
        cohort=SEAL,tail=receipt,test=JOB)
    bind(out,lock)
    if not (out/"selected.json").exists():
        train=[tensors(a) for a in training(cohort.prior,tail,source,records)]
        dev=[tensors(cohort.case(i,"dev")) for i in range(100)]
        fit(out,lock,device,net,train,dev)
        del train,dev
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock) or sel["sha"]!=sha256(out/sel["file"]):raise ValueError("selection")
    net.load_state_dict(load(out/sel["file"]))
    net.eval()
    bank=TestBank(out,data)
    for part,count in (("val",400),("test",500)):
        rows=[]
        for i in range(count):
            path=out/part/f"{i:03}.json"
            sig=digest([sel,part,bank.idx[i] if part=="test" else cohort.idx["eval"][i]])
            if not path.exists():
                if part=="val":
                    a=cohort.case(i)
                    cold,_=cohort.cold(i,a)
                else:a,cold=bank.case(i)
                row=dict(case=i,**stats(a,cold,*infer(net,a,device)))
                atomic_json(path,dict(sig=sig,row=row))
            record=read_json(path)
            if record["sig"]!=sig:raise ValueError("resume")
            rows.append(record["row"])
            if i<2 or (i+1)%25==0:print("DUAL",part,i+1,flush=True)
        if part=="val":
            if sum(r["frames"] for r in rows)!=67996:raise ValueError("val coverage")
            table(out/"val.csv",rows)
    atomic_json(out/"run.json",dict(wall_s=perf_counter()-t0,source=bank.run["index"],
                peak_bytes=torch.cuda.max_memory_allocated(),timing="resident FP32 readout only, per-stage synchronized; no FM or waiting"))
    finish(out,rows,["curve.csv","dev100.csv","selected.json","val.csv"])


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
