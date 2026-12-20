"""Causal W readouts and conditional NullFlow (arXiv:2606.22696v2, Algorithms 1-2)."""
import torch
from torch import nn
from .recon_bank import derived,windows

ARMS=("b1","b2","b2i","b2d","b2u","bs","bset","bwmem","bmum","bupmem","bfmem","nw","nfm")
MEM=("bwmem","bmum","bupmem","bfmem")


def prepare(a):
    import numpy as np
    y,m,v=windows(a["y"],a["mask"])
    mu,_,dm,innov=derived(a["z"],a["y"],a["mask"])
    low=(y[:,:,::2]+y[:,:,1::2])*.5
    high=(y[:,:,::2]-y[:,:,1::2])*.5
    pos=np.broadcast_to(np.linspace(-1,1,56,dtype="f")[None,None,:,None],(len(y),1,56,112))
    w=np.concatenate((low,high,np.broadcast_to(m[:,:,None],low.shape),
                      np.broadcast_to(v[:,:,None,None],low.shape),pos),axis=1)
    return dict(w=w,mu=mu,dm=dm,innov=innov,z=a["z"],obs=a["y"],mask=a["mask"],label=a["label"])


def merge(x):
    l,d=x.unbind(1)
    return torch.stack([l+d,l-d],2).flatten(1,2)


def ld(x):
    a,b=x[:,::2],x[:,1::2]
    return torch.stack([.5*(a+b),.5*(a-b)],1)


def project(x,data):
    return torch.where(data["mask"][:,None],data["obs"],x)


class Block(nn.Module):
    def __init__(self,c,d):
        super().__init__()
        self.f=nn.Sequential(nn.Conv2d(c,c,3,padding=d,dilation=d),nn.SiLU(),
                             nn.Conv2d(c,c,3,padding=1))
    def forward(self,x):
        return x+.2*self.f(x)


class Reader(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm
        self.enc=nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,8,3,padding=1),nn.SiLU())
        self.start=nn.Conv2d(13+4+16+4,32,3,padding=1)
        if arm in MEM:
            self.cell=nn.Conv2d(48,32,3,padding=1)
        self.net=nn.Sequential(*(Block(32,d) for d in (1,2,4,2,1)),nn.Conv2d(32,2,3,padding=1))

    def condition(self,a):
        w=a["w"]
        empty=torch.zeros_like(w[:,0])
        mu=dm=inn=sd=empty
        if self.arm not in ("b1","bwmem","nw"):
            mu=a["mu"]
        if self.arm in ("bs","bset","b2u","bupmem","bfmem","nfm"):
            dm,inn=a["dm"],a["innov"]
        elif self.arm=="b2i":
            inn=a["innov"]
        elif self.arm=="b2d":
            dm=a["dm"]
        if self.arm in ("bs","bset","nfm","bfmem"):
            sd=a["z"].std(1,unbiased=False)
        # Shared spatial encoder. Only set treatment exposes particle identity to convolution.
        if self.arm=="bset":
            u=a["z"]
        else:
            u=(mu if self.arm not in ("b1","bwmem","nw") else w[:,2])[:,None].expand(-1,4,-1,-1)
        h=self.enc(u.flatten(0,1)[:,None]).reshape(len(w),4,8,56,112)
        return torch.cat([w,torch.stack([mu,dm,inn,sd],1),h.mean(1),h.var(1,unbiased=False)],1)

    def forward(self,c,z=None,r=None,t=None,state=None):
        if z is not None:
            times=torch.stack([r,t],1).reshape(len(c),2,1,1).expand(-1,-1,56,112)
            c=torch.cat([c,ld(z),times],1)
        else:
            c=torch.cat([c,torch.zeros_like(c[:,:4])],1)
        x=self.start(c)
        if self.arm in MEM:
            if state is None:state=torch.zeros_like(x[:,:16])
            g,v=self.cell(torch.cat([x,state],1)).chunk(2,1)
            state=state+g.sigmoid()*(v.tanh()-state)
            x=x+torch.cat([state,state],1)
        return merge(self.net(x)),state


def null_loss(net,a,c,e,r,t):
    q=(~a["mask"])[:,None]
    x=a["label"]
    z=project((1-t)*x+t*e,a)
    def u(z,r,t):
        pred=net(c,z,r,t)[0]
        return q*(z-pred)/t
    with torch.no_grad():
        v=u(z,t,t)
        _,du=torch.func.jvp(u,(z,r,t),(v,torch.zeros_like(r),torch.ones_like(t)))
    V=u(z,r,t)+(t-r)*du.detach()
    return ((V-q*(e-x)).square()*q).mean()*112/98


def sample(net,c,a,e):
    t=e.new_ones(len(e),1,1)
    return project(net(c,project(e,a),t*0,t)[0],a)


def sequence(net,a,state=None):
    # contiguous [batch,time,...]. Never transmit reconstruction state to acquisition.
    b,t=a["w"].shape[:2]
    flat={k:x.flatten(0,1) for k,x in a.items()}
    c=net.condition(flat)
    if net.arm in MEM:
        frames=[]
        for ct in c.reshape(b,t,*c.shape[1:]).unbind(1):
            out,state=net(ct,state=state)
            frames.append(out)
        out=torch.stack(frames,1).flatten(0,1)
    else:
        out=net(c)[0]
    return project(out,flat).reshape(b,t,112,112),state
