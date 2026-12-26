"""Fixed Cartesian SENSE. The x Fourier axis was already inverted in meas27.
No learned weights. The Tikhonov reference is either zero or the last recovered
magnitude (ACS maps put the reconstructed image in the current local phase frame).
"""
import torch
from torch.nn import functional as F
from meas27.transfer_data import acs

# Frozen candidate list; the last two values are L2 penalty about zero and
# L2 penalty about the previous frame respectively.
GRID = {'cg003':(.003,0.), 'cg025':(.025,0.), 'ref04':(.003,.04), 'ref16':(.003,.16)}
NITER=14

def fwd(y):
    return torch.fft.fftshift(torch.fft.fft(torch.fft.ifftshift(y,dim=-1),
                                           dim=-1,norm='ortho'),dim=-1)

def inv(k):
    return torch.fft.fftshift(torch.fft.ifft(torch.fft.ifftshift(k,dim=-1),
                                            dim=-1,norm='ortho'),dim=-1)

def maps(obs):
    n=obs.shape[-1]
    w=obs.real.new_zeros(n)
    sl=acs(n//2)
    # Smooth roll-off of the ten compulsory central ky lines only.
    w[sl]=torch.hann_window(sl.stop-sl.start+2,periodic=False,device=w.device)[1:-1]
    v=inv(obs*w)
    a=F.avg_pool2d(torch.view_as_real(v).flatten(2,3).reshape(
        -1,1,v.shape[-2],n*2),(5,1),stride=1,padding=(2,0),count_include_pad=False)
    v=torch.view_as_complex(a.reshape(*v.shape,2))
    return v/v.abs().square().sum(1,keepdim=True).sqrt().clamp_min(1e-7)

def cg(y,mask,sens,lam,prior=None,eta=0.,steps=NITER):
    """Solve (A* A + (lam+eta) I) x = A* y + eta prior, complex inner products."""
    m=mask[:,None,None,:]
    def adjoint(v):
        return (sens.conj()*inv(torch.where(m,v,0.))).sum(1)
    def norm(v):
        return (v.conj()*v).real.sum((-2,-1),keepdim=True)
    rhs=adjoint(y)
    if prior is not None and eta:
        rhs=rhs+eta*prior
    else:
        eta=0.
    x=torch.zeros_like(rhs)
    r=rhs
    p=r
    r2=norm(r)
    tol=1e-14*r2
    for _ in range(steps):
        v=adjoint(fwd(sens*p[:,None]))+(lam+eta)*p
        den=(p.conj()*v).real.sum((-2,-1),keepdim=True)
        alpha=torch.where(r2>tol,r2/den.clamp_min(1e-26),0.)
        x=x+alpha*p
        r=r-alpha*v
        new=norm(r)
        p=r+torch.where(r2>tol,new/r2.clamp_min(1e-26),0.)*p
        r2=new
    return x

def complete(y,mask,sens,image):
    return torch.where(mask[:,None,None,:],y,fwd(sens*image[:,None]))

def solve(obs,mask,method,previous=None):
    # Protect the reader even if a simulator supplies an unmasked buffer.
    obs=torch.where(mask[:,None,None,:],obs,0.)
    sens=maps(obs)
    lam,eta=GRID[method]
    x=cg(obs,mask,sens,lam,previous,eta)
    # Reinsert actual coil samples, then report RSS on the same grid as the label.
    return inv(complete(obs,mask,sens,x)).abs().square().sum(1).sqrt()

def solve_series(x,m,method):
    if not GRID[method][1]:
        return torch.cat([solve(x[j:j+8],m[j:j+8],method) for j in range(0,len(x),8)])
    p=None
    out=[]
    for j in range(len(x)):
        p=solve(x[j:j+1],m[j:j+1],method,p)
        out.append(p)
    return torch.cat(out)
