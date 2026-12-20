"""A fixed score policy. Separate what it reads from what the next transition receives."""
import torch
from .local_correct import (packed, generator, depth_chart, measure, reveal, unroll,
                            process_noise, select)
from .calibrate_fm import joint


class Channels:
    def __init__(self,device):
        i=torch.arange(112,device=device,dtype=torch.float64)
        basis=(torch.pi/112*i[:,None]*(i[None]+.5)).cos()*(2/112)**.5
        basis[0]/=2**.5
        self.d=basis.float()

    def project(self,z,k):
        if k==112:
            return z
        return (z@self.d[:k].T)@self.d[:k]

    def view(self,z,mode):
        # Orthogonal subspaces. Centered K=4 deviations have only 3 free components.
        if mode=="base":
            return z
        path,part=mode.split("_")
        mu=z.mean(1,keepdim=True)
        if part=="m28":
            return (z-mu)+self.project(mu,28)
        if part not in ("d84","d56"):
            raise ValueError(mode)
        return mu+self.project(z-mu,int(part[1:]))

    def __call__(self,old,z,y,mask,mode):
        cut=self.view(z,mode)
        if mode.startswith("read_"):
            return cut,z
        if mode.startswith("write_") or mode=="base":
            return z,cut
        raise ValueError(mode)


def stats(z):
    v=z-z.mean(1,keepdim=True)
    flat=v.flatten(1,2)
    gram=flat.transpose(1,2)@flat/flat.shape[1]
    off=gram-torch.diag_embed(gram.diagonal(dim1=1,dim2=2))
    return z.mean(1),v.square().mean(1).sqrt(),off


def similarity(a,b):
    return torch.nn.functional.cosine_similarity(a.reshape(1,-1),b.reshape(1,-1)).squeeze()


def impulse(net,head,xx,z,m,n,times):
    # Condition on actual history at t-1. Alter only the depth-averaged
    # measurement at t. Replay the same subsequent evidence in each fork.
    ids=[t for t in times if t+4<len(xx)]
    prior=z[[t-2 for t in ids]]
    mt=m[ids]
    loc=torch.arange(112,device=z.device)
    dist=(loc[:,None]-loc).abs()[None].masked_fill(~mt[:,None],112).amin(-1)
    domains=[dist==0,dist==1,(dist>=2)&(dist<=3),dist>=4]
    snapshots={}
    for seed in range(2):
        rng=generator(z.device,n,"impulse",seed)
        true=null=prior
        for lag in range(5):
            ind=[t+lag for t in ids]
            mask=m[ind]
            y=reveal(xx[ind],mask)
            y0=y if lag else reveal(prior.mean(1).repeat_interleave(2,dim=1),mask)
            eps=process_noise(net,packed(net,true),rng)
            true=head.assimilate(net,true,y,mask,eps,None)
            null=head.assimilate(net,null,y0,mask,eps,None)
            if lag in (0,1,2,4):
                snapshots[seed,lag]=(stats(true),stats(null))
    init=stats(prior)
    result=[]
    for lag in (0,1,2,4):
        for d,domain in enumerate(domains):
            if not domain.any():
                continue
            row=[lag,d,domain.sum(),init[1].transpose(1,2)[domain].mean()]
            for j in (0,1,2):
                def take(q):
                    # Off-diagonal row for every target angle, including all partner columns.
                    return (q[j] if j==2 else q[j].transpose(1,2))[domain]
                a,b=snapshots[0,lag]
                c,e=snapshots[1,lag]
                v,w=take(a)-take(b),take(c)-take(e)
                row.extend([(take(a).mean()+take(c).mean())/2,(take(b).mean()+take(e).mean())/2,
                            ((v.square().mean()+w.square().mean())/2).sqrt(),similarity(v,w)])
            result.append(torch.stack([torch.as_tensor(x,device=z.device) for x in row]))
    return torch.stack(result).cpu().numpy()


@torch.no_grad()
def evaluate(net,head,xx,init,n,p,arms,times,expected):
    device=xx.device
    items=[xx[None],*init,torch.tensor([len(xx)],device=device)]
    mod=Channels(device)
    target=depth_chart(xx[1:])
    result={}
    idx=[t-2 for t in times if t<len(xx)]
    for tag in arms:
        def run(forced=None):
            return unroll(net,head,mod,items,tag,generator(device,n,"online"),forced=forced)
        z,m,_=run()
        z,m=z[0],m[0]
        if not (m.sum(1)==14).all():
            raise ValueError("budget")
        if tag=="base":
            torch.testing.assert_close(m,expected,atol=0,rtol=0)
            common=m
            base=forced=z
            s0=net.scores(packed(net,base[:-1]))
            # Under fixed scores, replacing every particle must leave all logits intact.
            for u,v in zip(head.selector(base[:-1],s0),head.selector(torch.zeros_like(base[:-1]),s0)):
                torch.testing.assert_close(u,v,rtol=0,atol=0)
            result["impulse"]=impulse(net,head,xx,z,m,n,times)
        else:
            torch.testing.assert_close(m[:2],common[:2],atol=0,rtol=0)
            forced=run(common[None])[0][0]
        result["mask_"+tag]=m.cpu().numpy()
        for label,u,free in (("own",z,~m[1:]),("fixed",forced,~common[1:]),
                             ("both",z,~(common[1:]|m[1:])),("bothbase",base,~(common[1:]|m[1:]))):
            result[label+"_"+tag]=measure(u,target,free).cpu().numpy()
        # Apply the selector at batch size one, as on the live path.
        prop=torch.cat([head.plan(net,u[None])[0] for u in forced[:-1]])
        if tag=="base":
            torch.testing.assert_close(prop,common[2:],rtol=0,atol=0)
        result["plan_"+tag]=prop[idx].cpu().numpy()
        s=net.scores(packed(net,forced[:-1]))
        a,b,c=stats(base)
        aa,bb,cc=stats(forced)
        # Offline score of the proposed SET. All arms use the same pre-action estimate.
        err=target[1:]-a[:-1]
        inc=joint(a[:-1],reveal(xx[2:],prop),prop,p)
        gain=1-(err-inc).square().sum((1,2))/err.square().sum((1,2)).clamp_min(1e-12)
        view=mod.view(forced,tag) if tag.startswith("write_") else forced
        result["memory_"+tag]=measure(view,target,~common[1:]).cpu().numpy()
        result["geometry_"+tag]=torch.stack([
            (a-aa).abs().mean(),(b-bb).abs().mean(),similarity(c,cc),
            similarity(s-s.mean(1,True),s0-s0.mean(1,True)),
            (prop&common[2:]).sum(1).float().mean(),gain.mean(),
            (z.mean(1)-a).abs().mean()]).cpu().numpy()
    return result
