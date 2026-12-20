"""One fixed-architecture training, development lock and causal evaluation per job."""
from pathlib import Path
from time import perf_counter as clock
import sys
import numpy as np
import torch
from .recon_bank import bank,item,bind,read_json,atomic_json,digest,sha256
from .rb_model import Reader,prepare,null_loss,sample,sequence,ARMS,MEM
from .rb_metrics import metrics
from .predict_run import configure,environment,save,load
from .predict_report import table,report_bundle
from .predict_core import generator,tick

EPOCHS=10
SEED=811
CLIP=8
BATCH=4


def clips(n,epoch,seed=SEED):
    rng=np.random.default_rng([seed,epoch])
    return [(int(i),int(rng.integers(1,n[i]-CLIP+1))) for i in rng.permutation(len(n))]


def data_for(a):
    # Canonical copies. Label cannot enter the neural input dictionary at inference.
    v=prepare(a)
    return {k:torch.from_numpy(np.ascontiguousarray(x)) for k,x in v.items()}


def mini(cache,plan,device):
    return {k:torch.stack([cache[i][k][s:s+CLIP] for i,s in plan]).to(device)
            for k in cache[0]}


def objective(net,a,key):
    if net.arm.startswith("n"):
        flat={k:v.flatten(0,1) for k,v in a.items()}
        c=net.condition(flat)
        x=flat["label"]
        t=.001+.999*torch.rand(len(x),1,1,generator=key,device=x.device)
        r=t*torch.rand(t.shape,generator=key,device=x.device)
        e=torch.randn(x.shape,device=x.device,generator=key)
        return null_loss(net,flat,c,e,r,t)
    y,_=sequence(net,a)
    return (y-a["label"]).square().mean()*112/98


@torch.no_grad()
def infer(net,a,device,i,*,all_samples=False,timing=False):
    # Vectorize strictly frame-local arms during development. Stream final readouts.
    frames={k:v.to(device) for k,v in a.items() if k!="label"}
    n=len(frames["w"])
    key=generator(device,"readout",i,SEED)
    outputs=[]
    times=[]
    state=None
    step=1 if timing else 12
    for j in range(0,n,step):
        v={k:x[j:j+step] for k,x in frames.items()}
        if timing:start=tick(device)
        if net.arm.startswith("n"):
            c=net.condition(v)
            noise=torch.randn(len(c),112,112,device=device,generator=key)
            y=sample(net,c,v,noise)
            if timing:first=tick(device)-start
            extra=[]
            if all_samples:
                for k in range(3):
                    alt=generator(device,"mc",i,j,k)
                    extra.append(sample(net,c,v,torch.randn(noise.shape,device=device,generator=alt)))
            pred=torch.stack([y,torch.stack([y,*extra]).mean(0)],1) if extra else y[:,None]
        else:
            y,state=sequence(net,{k:x[None] for k,x in v.items()},state)
            pred=y[0,:,None]
            if timing:first=tick(device)-start
        if timing:times.append((first,tick(device)-start))
        outputs.append(pred)
    x=torch.cat(outputs)
    if not torch.isfinite(x).all():raise FloatingPointError("readout")
    return x.cpu().numpy(),np.array(times)


def snapshot(path,model,opt,stats):
    save(path,dict(weights=model.state_dict(),optimizer=opt.state_dict(),stats=stats))


def restore(path,model,opt,signature):
    q=load(path)
    if q["stats"]["signature"]!=signature:raise ValueError("resume identity")
    model.load_state_dict(q["weights"])
    opt.load_state_dict(q["optimizer"])
    return q["stats"]


def train_plan(net,opt,raw,device,plan,key,epoch):
    losses=[]
    for j in range(0,len(plan),BATCH):
        cache=[]
        offsets=[]
        for b,(i,s) in enumerate(plan[j:j+BATCH]):
            a=raw[i]
            left=max(0,s-2)
            cache.append(data_for({k:v[left:s+CLIP] for k,v in a.items()}))
            offsets.append((b,s-left))
        a=mini(cache,offsets,device)
        opt.zero_grad(set_to_none=True)
        loss=objective(net,a,key)
        if not torch.isfinite(loss):raise FloatingPointError("loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss))
        if j==0 or (j+BATCH)%256==0:print("TRAIN",epoch,j+BATCH,np.mean(losses),flush=True)
    return losses


def fit(out,net,root,index,device,signature,*,extension=None,epochs=EPOCHS,patience=3):
    opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.0001)
    path=out/"state.pt"
    stats=dict(curve=[],best=-1e9,epoch=0,bad=0,signature=signature)
    if path.exists():stats=restore(path,net,opt,signature)
    # One bounded RAM copy of the small raw archives. Construct W only on the sampled clips.
    raw=[]
    for i in range(len(index["train"])):
        a=item(root,index,"train",i)
        if extension is not None:a=extension(i,a)
        raw.append({k:a[k] for k in ("mask","y","label","z")})
        if (i+1)%128==0:print("LOAD",i+1,flush=True)
    dev=[data_for(item(root,index,"dev",i)) for i in range(len(index["dev"]))]
    lengths=[len(r["z"]) for r in raw]
    for epoch in range(len(stats["curve"])+1,epochs+1):
        if stats["bad"]>=patience:break
        net.train()
        key=generator(device,"update",SEED,epoch)
        start=tick(device)
        plan=clips(lengths,epoch)
        if extension is not None:plan+=clips(lengths,epoch+1000)
        losses=train_plan(net,opt,raw,device,plan,key,epoch)
        train_s=tick(device)-start
        net.eval()
        scores=[]
        for i,a in enumerate(dev):
            pred,_=infer(net,a,device,i)
            err=pred[1:,0]-a["label"][1:].numpy()
            scores.append(float((10*np.log10(4/np.maximum(1e-12,(err**2).mean((1,2))))).mean()))
        val=float(np.mean(scores))
        if not np.isfinite(val):raise FloatingPointError("dev")
        row=dict(epoch=epoch,loss=float(np.mean(losses)),dev=val,train_s=train_s,
                 dev_s=tick(device)-start-train_s)
        print("DEV",row,flush=True)
        stats["bad"]=0 if val>stats["best"]+.01 else stats["bad"]+1
        if val>stats["best"]:
            stats.update(best=val,epoch=epoch)
            save(out/f"best-{epoch}.pt",net.state_dict())
        stats["curve"].append(row)
        snapshot(path,net,opt,stats)
    table(out/"curve.csv",stats["curve"])
    selected=out/f"best-{stats['epoch']}.pt"
    atomic_json(out/"selected.json",dict(epoch=stats["epoch"],score=stats["best"],
            file=selected.name,sha=sha256(selected),signature=signature))


def main(out,job,arm):
    if arm not in ARMS:raise ValueError(arm)
    start=clock()
    device=configure(False,3)
    torch.manual_seed(SEED)
    net=Reader(arm).to(device)
    root,_,index,seal=bank(out,job)
    lock=dict(revision=(out/"revision.txt").read_text().strip(),arm=arm,cache=job,seal=seal,
              params=sum(p.numel() for p in net.parameters()),epochs=EPOCHS,seed=SEED,batch=BATCH,
              clip=CLIP,patience=3,delta=.01,selection="dev mean warm PSNR, sample 1")
    bind(out,lock)
    atomic_json(out/"device.json",environment(device))
    if not (out/"selected.json").exists():fit(out,net,root,index,device,digest(lock))
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock) or sha256(out/sel["file"])!=sel["sha"]:raise ValueError("weights")
    net.load_state_dict(load(out/sel["file"]))
    net.eval()
    rows=[]
    for i in range(len(index["eval"])):
        path=out/"reports"/f"{i:03d}.json"
        identity=digest([sel,index["eval"][i]])
        if not path.exists():
            a=item(root,index,"eval",i)
            t0=clock()
            pred,dt=infer(net,data_for(a),device,i,all_samples=True,timing=True)
            wall=clock()-t0
            values=[]
            for k in range(pred.shape[1]):
                y=pred[:,k]
                v=metrics(a["label"],y,a["mask"],a["z"])
                values.append(dict(case=i,arm=arm+("_mean4" if k else ""),warm=len(y)-1,
                     **v,init_s=float(a["init_s"]),action_ms=np.mean(a["action_ms"][1:]),
                     acquisition_s=float(a["online_s"]),readout_ms=1000*dt[1:,k].mean(),
                     p95_ms=1000*np.quantile(dt[1:,k],.95),readout_wall_all_s=wall,
                     serial_s=float(a["online_s"])+dt[1:,k].sum(),nfe=4 if k else 1))
            atomic_json(path,dict(identity=identity,rows=values))
        item0=read_json(path)
        if item0["identity"]!=identity:raise ValueError("case signature")
        rows+=item0["rows"]
        if (i+1)%16==0:print("EVAL",i+1,flush=True)
    if sum(r["warm"] for r in rows if r["arm"]==arm)!=6031:raise ValueError("incomplete")
    table(out/"cases.csv",rows)
    atomic_json(out/"run.json",dict(wall_s=clock()-start,peak=torch.cuda.max_memory_allocated()))
    report_bundle(out,["device.json","model_run.json","curve.csv","selected.json","cases.csv","run.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("READOUT_OK",arm,len(rows),flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
