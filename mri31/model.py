"""Physical acquisition only exposes a prefix ACS, then the budgeted union.
Policy labels are counterfactuals evaluated after choosing, in training only."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .physics import (reveal,rss,encode,adj,as_real,maps,project_particles,assimilate,
                      encoding_overlap,sample,ifft)
from .network import State,Reader,Belief,Selector,frames,greedy,spread

MODES=('mixed','past','pilot','geom','pair','joint','wide','point','blind')

class Model(nn.Module):
    def __init__(self,mode,width=None,steps=4):
        super().__init__()
        if mode not in MODES: raise ValueError(mode)
        self.mode=mode
        self.use=mode!='mixed'
        self.system=mode not in ('mixed','pilot','past')
        self.pair=mode in ('pair','joint','wide','blind')
        self.joint=mode in ('point','joint','wide','blind')
        self.point=mode=='point'
        self.width=d=width or (64 if mode=='wide' else 32)
        self.steps=steps
        self.reader=Reader(d,steps)
        if self.use:
            self.fm=Belief(d,self.point)
            self.policy=Selector(d)

    def choose(self,b,pilot,ctr,meta,budget,rnd,mode='active'):
        if b is None or mode!='active' or not self.use:
            density={'random':0.,'broad':1.5,'tight':5.0}.get(mode,3.0)
            return sample(ctr,budget.k,rnd,density),None
        scores=self.policy(b,pilot,ctr,meta,budget,self.mode!='past',self.system,self.pair)
        return greedy(*scores,ctr,budget.k,budget.acs),scores

    def update(self,b,y,m,ctr,noise):
        # No dependence on high-quality output or any previous reader state.
        y=reveal(y,m)
        pilot=reveal(y,ctr)
        s=maps(pilot,ctr,None if b is None else b.maps)
        ov=(encoding_overlap(s) if self.system else m.float()*0) if b is None else b.overlap
        raw=adj(y,s)
        if b is None:
            age=(~m).float()*8
            held=y
            q=raw
            sd=raw.real*0
            last=q
            prop=q
            memory=raw.real.new_zeros(len(m),4,*raw.shape[1:])
        else:
            age=(b.age+1)*(~m)
            held=torch.where(m[:,None,None,:],y,b.held)
            last=b.post.mean(1)
            q=b.forecast.mean(1)
            sd=b.spread
            memory=b.fh[:,:4]
            prop=q
            if self.joint and not self.point:
                with torch.no_grad():
                    p=b.forecast.detach()
                    prop=assimilate(p,project_particles(p,s),y,m)
        residual=y-reveal(encode(q,s),m)
        nu=adj(residual,s)
        if self.use:
            # All spatial features have an explicit image-domain interpretation.
            prior=prop+adj(y-reveal(encode(prop,s),m),s)
            age_image=adj(held*torch.exp(-age[:,None,None,:]/6.),s)
            low=adj(pilot,s)
            psf=ifft(m.float()).abs()[:,None,:].expand_as(raw.real)
            xs=torch.cat((frames(raw,low),frames(q,last),frames(nu,age_image),
                          as_real(prior),sd[:,None],psf[:,None],rss(residual)[:,None],memory),1)
            post,fc,h,ctx=self.fm(xs,prior,b is None,noise)
            fs=spread(fc) if not self.point else ctx[1][:,2:].mean(1)
            st=State(s,ov,held,age,post,fc,fs,h)
        else:
            st=State(s,ov,held,age,raw[:,None],raw[:,None],sd,memory)
            ctx=None
        if self.joint:
            ps=spread(st.post) if not self.point else ctx[1][:,:2].mean(1)
            inp=(prop,nu,ps,st.post.mean(1))
        else:
            # Pure recurrent SENSE prior shared by mixed, past, pilot, geom, pair.
            # Only raw acquisition memory, not FM predictions, reaches this readout.
            base=adj(held*torch.exp(-age[:,None,None,:]/6.),s)
            inp=(base,raw-base,raw.real*0,raw)
        return st,inp,ctx

    def reconstruct(self,st,inp,y,m,mem,lag):
        return self.reader(reveal(y,m),m,st,inp,mem,lag)

    def exchanges(self,full,ytrue,old,mem,m,ctr,noise,draw,scores,size):
        # Match the same planned prefix, observation history AND noise.
        # Compare complete sets with 1, 3 or 5 free lines exchanged together.
        with torch.no_grad():
            drop=draw[:,0].masked_fill(~(m&~ctr),-1).topk(size,1).indices
            keep=m.scatter(1,drop,False)
            choices=[m]
            for draw_j in draw[:,1:].unbind(1):
                ids=draw_j.masked_fill(m,-1).topk(size,1).indices
                choices.append(keep.scatter(1,ids,True))
            risk=[]
            for u in choices:
                obs=reveal(full,u)
                if self.mode=='blind':
                    im=rss(obs)
                else:
                    st,inp,_=self.update(old.stop(),obs,u,ctr,noise)
                    _,im,_,_=self.reconstruct(st,inp,obs,u,mem.stop(),False)
                risk.append((im-ytrue).square().mean((-2,-1)))
            losses=torch.stack(risk,dim=1)
            target=(-losses/losses.mean(1,keepdim=True).clamp_min(1e-7)*35).softmax(1)
        unary,pair=scores
        arms=torch.stack(choices,1).float()
        with torch.autocast(device_type=arms.device.type,enabled=False):
            value=((unary[:,None]+.5*(arms@pair))*arms).sum(2)
        return -(target*F.log_softmax(value,1)).sum(1)

def reconstruction_loss(im,fitted,target,y):
    # Full complex coil supervision outside measurements, plus structural gradients.
    d=im-target
    grad=(d.diff(dim=-1).abs().mean((1,2))+d.diff(dim=-2).abs().mean((1,2)))
    fk=(fitted-y).abs().square().sum((1,2,3))/y.abs().square().sum((1,2,3)).clamp_min(1e-8)
    return d.abs().mean((1,2))+3*d.square().mean((1,2))+.1*grad+.08*fk
