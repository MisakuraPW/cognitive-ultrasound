"""One-frame, display-only correction. Neither the FM state nor reader memory is modified."""
import torch
from torch import nn
from torch.nn import functional as F
from .rb_model import Block,ld,merge

MODES=("w","fm","joint","plain")


def neighborhood(x):
    """Offsets -4..+4, depth -1..+1; zero beyond both edges."""
    return F.unfold(x,(3,9),padding=(1,4)).reshape(len(x),x.shape[1],27,56,112)


def slopes(z):
    # Every offset refers to the same particle at t. Matched deviations, shrink toward zero.
    e=z-z.mean(1,keepdim=True)
    v=e.square().mean(1,keepdim=True)
    cov=(neighborhood(e)*e[:,:,None]).mean(1,keepdim=True)
    return (.5*cov/(neighborhood(v)+.0025)).clamp(-1,1)


class Feedback(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode
        self.register_buffer("depth",torch.linspace(-1,1,56)[None,:,None])
        # Inputs: 32 recurrent, 2 image, 2 innovation, 2 masks, depth, 3 FM, 2 joint.
        self.features=nn.Sequential(nn.Conv2d(44,32,3,padding=1),nn.SiLU(),
                                    Block(32,1),Block(32,1),Block(32,2))
        self.kernel=nn.Conv2d(32,54,1)
        nn.init.zeros_(self.kernel.weight)
        nn.init.zeros_(self.kernel.bias)

    def forward(self,img,h,h1,y,mask,y1,m1,z,z1):
        # img and h are frozen outputs for t. y1 has 14 newly available columns of t+1.
        nu=ld((y1-img).masked_fill(~m1[:,None],0))
        mu=z.mean(1)
        masks=torch.stack((mask,m1),1)[:,:,None].expand(-1,-1,56,-1)
        fm=torch.stack((mu,z1.mean(1)-mu,z.std(1,unbiased=False)),1)
        if self.mode=="w":fm=torch.zeros_like(fm)
        if self.mode=="joint":
            patch=neighborhood(nu)
            product=slopes(z)*patch
            hint=product.sum(2)/3
        else:hint=torch.zeros_like(nu)
        u=torch.cat((h,h1-h,ld(img),nu,masks,self.depth.expand_as(mu)[:,None],fm,hint),1)
        b=self.kernel(self.features(u)).reshape(len(img),2,27,56,112)
        if self.mode=="plain":
            weights=torch.linspace(-1,1,27,device=b.device)[None,None,:,None,None]
            delta=(b.tanh()*weights).sum(2)/(27**.5)
        else:
            values=neighborhood(nu)
            if self.mode=="joint":values=values+product
            delta=(b.tanh()*values).sum(2)
        return torch.where(mask[:,None],y,img+merge(delta))
