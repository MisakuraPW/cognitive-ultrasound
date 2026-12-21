"""One independent conditional flow. No teacher output used for initialization or training."""
from pathlib import Path
import sys
import torch
from torch import nn
import numpy as np
from .rb_start import (sparse_pair,train_images,case,setup_start,serial,assess,
                       read_json,atomic_json,digest,bind,sha256)
from .rb_cold import interpolate
from .rb_model import Block
from .rb_testbank import load,table
from .rb_memory import save,snapshot,restore

SEED=811
LIMIT=36


class ColdFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("depth",torch.linspace(-1,1,56)[None,:,None])
        self.body=nn.Sequential(nn.Conv2d(7,32,3,padding=1),nn.SiLU(),
            *(Block(32,k) for k in (1,2,4,3,1)),nn.Conv2d(32,1,3,padding=1))

    def condition(self,y,m):
        low=sparse_pair(y,m)
        detail=((y[:,::2]-y[:,1::2])*.5).masked_fill(~m[:,None],0)
        base=interpolate(low,m)
        return torch.stack([base,low,detail,m[:,None].expand_as(low),self.depth.expand_as(low)],1)

    def forward(self,z,c,t):
        features=torch.cat((c,z[:,None],t.expand_as(z)[:,None]),1)
        return self.body(features)[:,0].masked_fill(c[:,3].bool(),0)

    def draw(self,y,m,rng,method):
        c=self.condition(y,m).expand(4,-1,-1,-1)
        z=c[:,0]+.3*torch.randn(4,56,112,generator=rng,device=y.device)*(~m[:,None])
        for j in range(4):
            z=z+.25*self(z,c,z.new_full((4,1,1),j/4))
        return torch.where(m[:,None,None],c[:1,1:2],z.clamp(-1,1)[None])

    def loss(self,x,g):
        # Measured values remain fixed for all t. True unmeasured pixels enter only the FM path/target.
        b=len(x)
        rank=torch.rand(b,112,device=x.device,generator=g)
        m=torch.zeros_like(rank,dtype=torch.bool).scatter(1,rank.topk(14,dim=1).indices,True)
        phase=torch.randint(8,(b//2,1),device=x.device,generator=g)
        m[:b//2]=torch.arange(112,device=x.device)[None]%8==phase
        c=self.condition(x*m[:,None],m)
        target=(x[:,::2]+x[:,1::2])*.5
        noise=.3*torch.randn(target.shape,device=x.device,generator=g)
        a=c[:,0]+noise*(~m[:,None])
        t=torch.rand(b,1,1,device=x.device,generator=g)
        v=self(a+t*(target-a),c,t)
        return ((v-(target-a)).square()*(~m[:,None])).mean()*112/98


def train(out,model,lock,device,images,nets,dev):
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.0001)
    p=out/"state.pt"
    sig=digest(lock)
    st=restore(p,model,opt,sig) if p.exists() else dict(signature=sig,curve=[],best=-1e9,bad=0,dev=[])
    data=torch.as_tensor(images.reshape(-1,112,112))
    for epoch in range(len(st["curve"])+1,LIMIT+1):
        if st["bad"]>=7:break
        model.train()
        idx=torch.randperm(len(data),generator=torch.Generator().manual_seed(SEED+epoch))
        g=torch.Generator(device=device).manual_seed(9011+epoch)
        losses=[]
        for batch in idx.split(32):
            opt.zero_grad(set_to_none=True)
            loss=model.loss(data[batch].to(device),g)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        model.eval()
        vals=[]
        for i,(name,x,m) in enumerate(dev):
            pred,_,_=serial(nets,model.draw,"flow","same",name,x,m,device)
            psnr=10*np.log10(4/np.maximum(1e-12,np.square(pred-x).mean((1,2))))
            v=float(.5*psnr[0]+.5*psnr[1:].mean())
            vals.append(v)
            st["dev"].append(dict(case=i,epoch=epoch,first=float(psnr[0]),warm8=float(psnr[1:].mean()),score=v))
        val=float(np.mean(vals))
        if not np.isfinite(val) or len(vals)!=100:raise ValueError("dev")
        st["bad"]=0 if val>st["best"]+.005 else st["bad"]+1
        if val>st["best"]:
            st.update(epoch=epoch,best=val)
            save(out/f"best-{epoch}.pt",model.state_dict())
        st["curve"].append(dict(epoch=epoch,loss=np.mean(losses),score=val))
        snapshot(p,model,opt,st)
        print("FLOW_DEV",epoch,val,flush=True)
    table(out/"curve.csv",st["curve"])
    table(out/"dev100.csv",st["dev"])
    file=f"best-{st['epoch']}.pt"
    atomic_json(out/"selected.json",dict(signature=sig,epoch=st["epoch"],best=st["best"],file=file,
        sha=sha256(out/file),stop="patience" if st["bad"]>=7 else "budget"))


def main(out,data):
    device,group,nets,lock,c=setup_start(out,data,"flow")
    torch.manual_seed(SEED)
    model=ColdFlow().to(device)
    lock.update(epochs=LIMIT,patience=7,particles=4,nfe=4,std=.3,
        dev="0.5 first PSNR + 0.5 subsequent eight mean PSNR, original mask, 100 cases")
    bind(out,lock)
    if not (out/"selected.json").exists():
        dev=[case(group,None,data,"dev",i,9) for i in range(100)]
        train(out,model,lock,device,train_images(data,c),nets,dev)
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock) or sel["sha"]!=sha256(out/sel["file"]):raise ValueError("checkpoint")
    model.load_state_dict(load(out/sel["file"]))
    model.eval()
    assess(out,data,device,group,nets,dict(lock,selection=sel),model.draw,("flow",),
           ("curve.csv","dev100.csv","selected.json"))


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
