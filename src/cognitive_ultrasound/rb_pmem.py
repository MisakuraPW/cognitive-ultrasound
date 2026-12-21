"""Learn a private acquisition state with real frozen-reader counterfactual rewards."""
import sys
from pathlib import Path
import numpy as np
import torch
from .rb_standard import (Reader,Feedback,Legacy,attach,WEIGHTS,frozen,table,bind,environment,
    atomic_json,read_json,digest,sha256,configure,case,aggregate,samples,tick,raw,video,cohort,
    report_bundle,fingerprint)
from .rb_train import save,snapshot,restore,load
from .rb_choose import input_step,sequence,depth_grid,packed,process_noise,reveal,generator,coverage
from .rb_actions import branch
from .rb_age import gaps
from .rb_increment import dev
from .hset import select
from .rb_pmem_policy import MemoryPolicy,MemoryStream

EPOCHS=8
SEED=811
BLOCK=8
BATCH=8
K=5


def components(root,d):
    models,hashes=frozen(root,"jumpf",d)  # original F0 assimilation only, no old selector
    net=Reader("bfmem")
    head=Feedback("plain")
    hashes["reader"]=attach(root,2017792,net,WEIGHTS["reader.pt"])
    hashes["feedback"]=attach(root,2029460,head,"9ec6cfbd08681897c9ea65d56ce2c95bff3806e1efb5b050c84819ca8a7962d8")
    return models,Legacy(net,head).to(d).eval().requires_grad_(False),hashes


@torch.no_grad()
def propose(b,w,random):
    # No image argument. For each video select a random greedy prefix,
    # compare two leading and three random candidates on one common suffix.
    n=len(b)
    d=b.device
    action,order=select(b,w)
    pos=torch.randint(14,(n,1),generator=random,device=d)
    prefix=torch.zeros_like(action).scatter(1,order,torch.arange(14,device=d)[None]<pos)
    score=b+(prefix.float()[:,None]@w).squeeze(1)
    best=score.masked_fill(prefix,-torch.inf).topk(2,1).indices
    noise=torch.rand(b.shape,device=d,generator=random)
    shuffle=noise.masked_fill(prefix.scatter(1,best,True),-1).topk(16,1).indices
    cols=torch.cat([best,shuffle[:,:3]],1)
    fill=shuffle[:,3:]
    common=prefix.scatter(1,fill,torch.arange(13,device=d)[None]<(13-pos))
    plans=common[:,None].expand(-1,K,-1).scatter(2,cols[:,:,None],True)
    return action,prefix,cols,plans


@torch.no_grad()
def utilities(nets,z,mu,history,h,plans,frame,eps,depth):
    # Independent FM + reader branch for every complete set. The continuation
    # is computed separately; alternative posteriors never enter the live state.
    def rep(v):return v.repeat_interleave(K,0)
    before=[tuple(rep(x) for x in f) for f in history]
    target=rep(frame)
    img=branch(nets,rep(z),rep(mu),before,rep(h),plans.flatten(0,1),target,rep(eps),depth)
    mse=(img-target).square().mean((1,2)).clamp_min(1.e-12)
    return (-10*torch.log10(mse/4)).reshape(-1,K)


def objective(b,w,prefix,cols,db,valid):
    # Centered relative quality. No supplied ranking from any acquisition model.
    pred=(b+(prefix.float()[:,None]@w).squeeze(1)).gather(1,cols)
    target=(db-db.mean(1,keepdim=True))/.15
    loss=torch.nn.functional.smooth_l1_loss(pred-pred.mean(1,keepdim=True),target,
                                           reduction="none",beta=.25).mean(1)
    return (loss*valid).sum()/valid.sum().clamp_min(1)


def rollout(actor,opt,models,reader,x,lengths,seed):
    d=x.device
    flow,net,head=models
    n=len(x)
    rng=torch.Generator(device=d).manual_seed(seed)
    draws=torch.Generator(device=d).manual_seed(seed+1000000)
    grid=depth_grid(d)
    mask=(torch.arange(112,device=d)%8==0)[None].expand(n,-1)
    with torch.no_grad():
        y=reveal(x[:,0],mask)
        z=torch.cat([flow.draw(y[i:i+1],mask[i:i+1],rng,"flow") for i in range(n)])
        one,history,mu=input_step([],None,z,y,mask,grid.expand(n,-1,-1))
        _,h=sequence(reader.net,one)
    private=actor.initial(n,d)
    costs=[]
    for start in range(1,x.shape[1],BLOCK):
        stop=min(x.shape[1],start+BLOCK)
        loss=[]
        opt.zero_grad(set_to_none=True)
        for t in range(start,stop):
            private,b,w=actor(actor.input(net,z),y,mask,private)
            # At the fourth and final transition of each block score alternative
            # sets. The actual continuation always uses the policy's greedy set.
            probe=(t==stop-1 or t==start+3)
            with torch.no_grad():
                if probe:mask,prefix,cols,plans=propose(b,w,draws)
                else:mask=select(b,w)[0]
                eps=process_noise(net,packed(net,z),rng)
                if probe:
                    db=utilities((net,head,reader.net),z,mu,history,h,plans,x[:,t],eps,grid)
                y=reveal(x[:,t],mask)
                z=head.assimilate(net,z,y,mask,eps,None)
                one,history,mu=input_step(history,mu,z,y,mask,grid.expand(n,-1,-1))
                _,h=sequence(reader.net,one,h)
            if probe:loss.append(objective(b,w,prefix,cols,db,t<lengths))
        cost=torch.stack(loss).mean()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        costs.append(cost.detach())
        private=private.detach()
    return torch.stack(costs)


def fit(out,lock,api,models,reader,groups,data,d):
    actor=api.policy
    opt=torch.optim.AdamW(actor.parameters(),lr=.002,weight_decay=.001)
    path=out/"state.pt"
    sig=digest(lock)
    state=restore(path,actor,opt,sig) if path.exists() else dict(signature=sig,curve=[],rows=[],best=-1e9)
    devset=[(n,video(data,"dev",n,d)) for n in groups["dev"]]
    cache=[video(data,"train",name,d) for name in groups["train"]]
    print("PMEM_DATA",len(cache),sum(map(len,cache)),flush=True)
    for e in range(len(state["curve"])+1,EPOCHS+1):
        actor.train()
        lr=.00015+.00185*(.5+.5*np.cos(np.pi*(e-1)/max(1,EPOCHS-1)))
        for g in opt.param_groups:g["lr"]=float(lr)
        start=tick(d)
        losses=[]
        order=np.random.default_rng(SEED+e).permutation(len(cache))
        for j,index in enumerate(order.reshape(-1,BATCH)):
            clips=[cache[i] for i in index]
            x=torch.nn.utils.rnn.pad_sequence(clips,batch_first=True)
            length=torch.tensor(list(map(len,clips)),device=d)
            losses.append(rollout(actor,opt,models,reader,x,length,SEED+1000*e+j))
            if j==0 or (j+1)%32==0:
                print("PMEM_TRAIN",actor.kind,e,j+1,float(losses[-1].mean()),round(tick(d)-start,2),flush=True)
        elapsed=tick(d)-start
        actor.eval()
        rows=dev(api,devset,e,None)
        value=float(np.mean([r["utility"] for r in rows]))
        if not np.isfinite(value):raise ValueError("dev")
        if value>state["best"]:
            file=f"best-{e}.pt"
            save(out/file,actor.state_dict())
            state.update(epoch=e,file=file,sha=sha256(out/file),best=value)
        state["curve"].append(dict(epoch=e,lr=float(lr),loss=float(torch.cat(losses).mean()),
            steps=sum(map(len,losses)),utility=value,train_s=elapsed,dev_s=tick(d)-start-elapsed))
        state["rows"].extend(rows)
        snapshot(path,actor,opt,state)
        table(out/"curve.csv",state["curve"])
        table(out/"dev.csv",state["rows"])
        print("PMEM_DEV",actor.kind,e,value,flush=True)
    atomic_json(out/"selected.json",{k:state[k] for k in ("file","sha","epoch","best","signature")})

def main(out,data,arm):
    d=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("GPU")
    atomic_json(out/"device.json",environment(d))
    start=tick(d)
    identity,groups=cohort()
    files={part:[fingerprint(data/("val" if part=="dev" else part)/name) for name in names]
           for part,names in groups.items()}
    t=tick(d)
    models,reader,hashes=components(out.parent,d)
    torch.manual_seed(SEED)
    actor=MemoryPolicy(arm).to(d).eval()
    loaded=tick(d)-t
    job=int(out.name.split("-")[-1])
    lock=dict(protocol="sparse-stream-v1",arm=arm,source=job,revision=(out/"revision.txt").read_text().strip(),
        test=digest(groups["test"]),cohort=identity,groups=digest(groups),files=digest(files),
        precision="FP32",cold_cache=False,weights=hashes,seed=SEED,epochs=EPOCHS,batch=BATCH,block=BLOCK,
        parameters=sum(p.numel() for p in actor.parameters()),alternatives=K,
        training="on-policy prefixes; conditional one-step paired frozen BFmem quality",
        selection="best dev100 mean immediate and lag1 t=1..N-2",
        timing="synchronized sparse-stream-v1 GPU display")
    bind(out,lock)
    if not (out/"selected.json").exists():
        fit(out,lock,MemoryStream(models,reader,actor,d),models,reader,groups,data,d)
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock) or sha256(out/sel["file"])!=sel["sha"]:raise ValueError("choice")
    t=tick(d)
    actor.load_state_dict(load(out/sel["file"]))
    actor.eval().requires_grad_(False)
    loaded+=tick(d)-t
    api=MemoryStream(models,reader,actor,d)
    eager=MemoryStream(models,reader,actor,d,False)
    t=tick(d)
    samples(api,torch.zeros(10,112,112,device=d),"warm",True)
    startup=dict(load_s=loaded,capture_s=api.capture_s,warmup_s=tick(d)-t)
    atomic_json(out/"startup.json",startup)
    for part,total in (("val",67996),("test",88167)):
        cases=[]
        for i,name in enumerate(groups[part]):
            p=out/part/f"{i:03}.json"
            sig=digest([sel,part,name,i])
            if not p.exists():
                value=case(api,video(data,part,name,d),name,i,None,("now","late"),eager if i<2 else None,True)
                m=np.unpackbits(np.frombuffer(bytes.fromhex(value["bits"]),np.uint8)).reshape(-1,112).astype(bool)
                if not np.array_equal(m[0],np.arange(112)%8==0) or not (m.sum(1)==14).all():
                    raise ValueError("mask")
                for r in value["rows"]:r.update(**gaps(m),**coverage(m))
                atomic_json(p,dict(sig=sig,**value))
            r=read_json(p)
            if r["sig"]!=sig:raise ValueError("resume")
            cases.append(r)
            if i<2 or (i+1)%50==0:print("PMEM_EVAL",arm,part,i+1,round(tick(d)-start,1),flush=True)
        if sum(c["rows"][0]["frames"] for c in cases)!=total:raise ValueError("coverage")
        if part=="val":table(out/"val.csv",[r for c in cases for r in c["rows"]])
    rows,times,standard=aggregate(cases,("now","late"),False,dict(group="memory",arm=arm,seed=SEED,
        source=job,device=torch.cuda.get_device_name(),precision="FP32",cold_cache=False,**startup))
    table(out/"cases.csv",rows)
    table(out/"summary.csv",times)
    table(out/"standard.csv",standard)
    atomic_json(out/"run.json",dict(seconds=tick(d)-start,selection=sel,standard=standard))
    report_bundle(out,["model_run.json","device.json","curve.csv","dev.csv","selected.json","startup.json",
        "val.csv","cases.csv","summary.csv","standard.csv","run.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("PMEM_OK",arm,500,88167,flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
