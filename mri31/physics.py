"""All spatial arrays are native (readout x, phase y). The ADC FFT and FOV crop
were done on each readout independently. Synthesis is therefore a 1-D ky FFT.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

def fft(x):
    return torch.fft.fftshift(torch.fft.fft(torch.fft.ifftshift(x,dim=-1),dim=-1,norm='ortho'),dim=-1)

def ifft(y):
    return torch.fft.fftshift(torch.fft.ifft(torch.fft.ifftshift(y,dim=-1),dim=-1,norm='ortho'),dim=-1)

def encode(x, s):
    return fft(s*x[:,None])

def adj(y, s):
    return (ifft(y)*s.conj()).sum(1)

def rss(y):
    return torch.linalg.vector_norm(ifft(y),dim=1)

def reveal(y, mask):
    return torch.where(mask[:,None,None,:],y,0.)

def consistent(x,y,m,s):
    return torch.where(m[:,None,None,:],y,encode(x,s))

def as_real(z):
    return torch.stack((z.real,z.imag),dim=1)

def as_complex(x):
    return torch.complex(x[:,0].float(),x[:,1].float())

@dataclass(frozen=True)
class Budget:
    w: int
    r: int
    protocol: str
    @property
    def acs(self):
        return max(4, 2*round(.04*self.w))
    @property
    def k(self):
        if self.protocol=='total': return math.ceil(self.w/self.r)
        if self.protocol=='outer': return self.acs+math.ceil((self.w-self.acs)/self.r)
        raise ValueError(self.protocol)
    def center(self,b,dev):
        if not self.acs<self.k<self.w: raise ValueError(self)
        lo=self.w//2-self.acs//2
        j=torch.arange(self.w,device=dev)
        return ((j>=lo)&(j<lo+self.acs)).expand(b,-1)
    def info(self):
        return dict(protocol=self.protocol,R=self.r,acs=self.acs,ky=self.w,lines=self.k,
                    actual_R=self.w/self.k,outer_R=(self.w-self.acs)/(self.k-self.acs))

def sample(center,k,rnd,density):
    coord=(torch.arange(center.shape[1],device=rnd.device)-center.shape[1]//2)/(center.shape[1]/2)
    score=-( -rnd.clamp(1e-6,1-1e-6).log()).log() - density*coord.abs()
    return torch.zeros_like(center).scatter_(1,score.masked_fill(center,1e6).topk(k,1).indices,True)

def scale_from_center(y,center):
    # No future/peripheral samples in intensity calibration.
    a=rss(reveal(y,center))
    return (torch.quantile(a.flatten(1),.995,dim=1)*1.5).clamp_min(1e-8)

def maps(pilot, center, old=None):
    # A complex low-resolution coil vector, with voxelwise phase aligned
    # to the previous coil basis. Never require a future cine reference.
    idx=torch.arange(pilot.shape[-1],device=pilot.device)
    edge=center.sum(1,keepdim=True)/2+1.
    win=(.5+.5*torch.cos(math.pi*(idx-idx.numel()//2)/edge))*center
    low=ifft(reveal(pilot,center)*win[:,None,None,:])
    u=torch.view_as_real(low).permute(0,1,4,2,3)
    h=F.avg_pool2d(u.flatten(1,2),(5,1),stride=1,padding=(2,0),count_include_pad=False)
    h=h.reshape(u.shape)
    v=torch.complex(h[:,:,0],h[:,:,1])
    def norm(a):return a/torch.linalg.vector_norm(a,dim=1,keepdim=True).clamp_min(1e-7)
    now=norm(v)
    if old is None:return now
    dot=(old.conj()*now).sum(1,keepdim=True)
    aligned=now*dot.conj()/dot.abs().clamp_min(1e-7)
    return norm(old*.8+aligned*.2)

def encoding_overlap(s):
    """Normalized block Gram energy ||E_j E_l^H||_F^2 for each ky offset.
    E_j = Fourier row j times coil maps. Chunk x for bounded coil-pair memory.
    """
    b,c,h,w=s.shape
    out=s.real.new_zeros(b,w)
    chunk=max(1,4_000_000//(b*c*c*w))
    for a in s.split(chunk,dim=2):
        p=a[:,:,None]*a[:,None].conj()
        out+=torch.fft.fft(p,dim=-1).abs().square().sum((1,2,3))
    return out/out[:,:1].clamp_min(1e-9)

def project_particles(p,s):
    return fft(p[:,:,None]*s[:,None])

def gram_lines(yp):
    # Real and imaginary components of each coil are distinct observations.
    d=yp-yp.mean(1,keepdim=True)
    v=d.flatten(2,3).transpose(1,3)
    # [batch,ky,coil*x,particle]
    g=v.mH@v
    return g.real/max(1,yp.size(1)-1)

def assimilate(p,yp,y,m):
    """Ridge ensemble innovation in the centered particle span. A proposal,
    not an exact posterior. Regularize even where variance vanishes."""
    n=yp.shape[1]
    ref=yp.mean(1)
    q=p.mean(1)
    d=(yp-ref[:,None])*m[:,None,None,None,:]
    flat=d.flatten(2)
    g=(flat@flat.mH).real
    nu=reveal(y-ref,m).flatten(1)
    b=(flat.conj()@nu.unsqueeze(-1)).real
    ridge=.08*g.diagonal(dim1=-2,dim2=-1).sum(1)/n+.01*nu.abs().square().sum(1)+1e-5
    eye=torch.eye(n,device=p.device)
    with torch.autocast(device_type=p.device.type,enabled=False):
        a=torch.linalg.solve_ex(g+ridge[:,None,None]*eye,b)[0].squeeze(-1).clamp(-3,3)
    return q+((p-q[:,None])*a[:,:,None,None]).sum(1)
