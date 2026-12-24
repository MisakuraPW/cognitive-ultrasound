"""Independent cold API. The only patient inputs are 14 measured columns and their mask."""
import torch
import numpy as np
from torch.nn import functional as F


def sparse_pair(y,m):
    return ((y[:,::2]+y[:,1::2])*.5).masked_fill(~m[:,None],0)


def interpolate(y,m):
    width=y.shape[-1]
    grid=torch.arange(width,device=y.device)[None].expand(len(y),-1)
    a=torch.where(m,grid,-1).cummax(1).values
    b=torch.where(m,grid,width).flip(1).cummin(1).values.flip(1)
    a=torch.where(a<0,b,a)
    b=torch.where(b>=width,a,b)
    w=(grid-a)/(b-a).clamp_min(1)
    lo=y.gather(2,a[:,None].expand_as(y))
    hi=y.gather(2,b[:,None].expand_as(y))
    return lo+(hi-lo)*w[:,None]


def estimate(train):
    # Each video contributes eight frames. Only training data determine prior statistics.
    q=np.asarray(train,dtype=np.float64).reshape(-1,8,7,112).transpose(1,0,2,3).reshape(8,-1,112)
    mean=q.mean(1)
    x=q-mean[:,None]
    cov=x.transpose(0,2,1)@x/len(x[0])
    return mean.astype("f"),cov.astype("f")


class Analytic:
    def __init__(self,stats,device):
        self.mean,self.cov=[torch.as_tensor(v,device=device) for v in stats]
        self.eye=torch.eye(14,device=device)
        self.L=torch.linalg.cholesky(self.cov+.0001*torch.eye(112,device=device))
        self.cols=torch.arange(112,device=device)
        self.ridge=.0025

    def __call__(self,y,m,rng,method):
        low=sparse_pair(y,m)
        eps=torch.randn(4,56,112,generator=rng,device=y.device)
        eps=F.avg_pool2d(eps[:,None],(3,1),stride=1,padding=(1,0))[:,0]*3**.5
        if method=="interp":
            z=interpolate(low,m)+.12*eps
        elif method=="gauss":
            idx=torch.where(m[0],self.cols,112).sort().values[:14]
            cross=self.cov.index_select(2,idx)
            gain=torch.linalg.solve(cross.index_select(1,idx)+self.ridge*self.eye,cross.transpose(1,2))
            v=eps.reshape(4,8,7,112)@self.L.transpose(1,2)+self.mean[:,None]
            yy=low.reshape(8,7,112).index_select(2,idx)
            noise=torch.randn(4,8,7,14,device=y.device,generator=rng)*self.ridge**.5
            z=(v+(yy-v.index_select(3,idx)-noise)@gain).reshape(4,56,112)
        else:raise ValueError(method)
        return torch.where(m[:,None,None],low[:,None],z.clamp(-1,1)[None])
