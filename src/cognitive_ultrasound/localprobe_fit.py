"""Matched joint prediction with cross-video sources and frozen validation selection."""
import json,sys,hashlib,time,os
from pathlib import Path
import numpy as np
from .localprobe_data import design,groups,ci,grid,write_json,means,curves

def load(root,split):
    manifest=json.loads((root/'ready.json').read_text())
    for f in [split+'.npz','locked.json']:
        assert hashlib.sha256((root/f).read_bytes()).hexdigest()==manifest[f]
    cuts=json.loads((root/'locked.json').read_text())['train']['main0']['cuts']
    with np.load(root/(split+'.npz')) as data:
        n=data['n']
        clips=np.split(data['x'],n.cumsum()[:-1])
    i=np.repeat(np.arange(len(n)),n-2)
    z=np.concatenate([design(x,0,'main') for x in clips])
    g,j=groups(z,cuts)
    return dict(i=i,w=1./(n[i]-2),g=g,j=j,z=z,
        y=np.concatenate([x[2:,-2:] for x in clips]),old=np.concatenate([x[1:-1,-2:] for x in clips]),
        history=np.concatenate([x[1:-1,:14] for x in clips]),now=np.concatenate([x[2:,:-2] for x in clips]))

def bank(d):
    rng=np.random.default_rng(811)
    rows=[]
    for fold in range(3):
        for g in range(4):
            idx=np.flatnonzero((d['g']==g)&(d['i']%2!=fold))
            p=d['w'][idx]
            ix=rng.choice(idx,32768,p=p/p.sum())
            assert np.all(d['i'][ix]%2!=fold)
            rows.append(d['old'][ix])
    return tensor(np.stack(rows)*5)

def tensor(x):return torch.as_tensor(x,device=device)

def prep(d,train,continuous):
    c=np.eye(4)[d['g']]
    b=np.eye(3)[d['j']]
    if continuous:
        c=np.c_[c,d['z'][:,:2]*5]
        b=np.c_[b,d['z'][:,2]*5]
    # J never enters source selection.
    return tuple(map(tensor,[np.c_[c,b].astype('f'),d['g']+4*(d['i']%2 if train else 2),
                              d['y']*5,(d['w']/d['w'].mean()).astype('f')]))

def source(kind,k,m):
    if kind=='noise':return torch.randn(len(k),m,2,device=device)
    if kind=='gaussian':
        return center[k]+torch.randn(len(k),m,2,device=device)@chol[k]
    u=pool[k[:,None],torch.randint(pool.size(1),(len(k),m),device=device)]
    return u+.25*torch.randn_like(u) if kind=='jitter' else u

def mixture(r):
    r=r.reshape(-1,12,5)
    return r[:,:,0].log_softmax(1),r[:,:,1:3],r[:,:,3:].clamp(-5,2)

def loss(net,kind,c,k,y):
    if kind=='mean':return (net(c)-y).square().mean(1)
    if kind=='density':
        p,m,s=mixture(net(c))
        return -torch.logsumexp(p-(s+.5*((y[:,None]-m)*(-s).exp()).square()).sum(2),1)
    u=source(kind,k,1)[:,0]
    t=torch.rand_like(y[:,:1])
    return (net(torch.cat([c,u+t*(y-u),t],1))-(y-u)).square().mean(1)

def sample(net,kind,c,k,m,n):
    if kind=='mean':return net(c)[:,None].expand(-1,m,2)
    if kind=='density':
        p,a,s=mixture(net(c))
        idx=torch.multinomial(p.exp(),m,True)[:,:,None].expand(-1,-1,2)
        return a.gather(1,idx)+s.gather(1,idx).exp()*torch.randn_like(idx,dtype=torch.float)
    x=source(kind,k,m)
    b=c[:,None].expand(-1,m,-1)
    for r in range(n):
        x=x+net(torch.cat([b,x,torch.full_like(x[:,:,:1],r/n)],2))/n
    return x

def score(x,y):
    def project(a):return torch.cat([a,a.sum(-1,True),a[...,:1]-a[...,1:]],-1)
    m=x.size(1)
    a=project(x)
    coeff=(2*torch.arange(m,device=device)+1-m)/m
    crps=((a-project(y)[:,None]).abs()-a.sort(1).values*coeff[None,:,None]).mean(1)
    es=(x-y[:,None]).norm(dim=2).mean(1)-.5*torch.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist').mean((1,2))
    return torch.cat([crps,es[:,None]],1)/5

def response(d,pred,ref):
    w=d['w']
    key=3*d['g']+d['j']
    # count sampled endpoints at the first enclosing threshold
    bins=np.searchsorted(grid,pred[:,:,0])
    h=np.bincount((key[:,None]*202+bins).ravel(),np.repeat(w,pred.shape[1]),minlength=12*202)
    f=h.reshape(4,3,202).cumsum(2)
    f=f[:,:,:-1]/f[:,:, -1:]
    c=f-(ref['p'][:,:,None]*f).sum(1,keepdims=True)
    weights=np.bincount(key,w).reshape(4,3,1)/w.sum()
    def dot(a,b):return float((a*b*weights).sum()*.01)
    r=ref['C']
    return c,[dot(c-r,c-r),dot(c,r)/max(1e-15,(dot(c,c)*dot(r,r))**.5), (dot(c,c)/dot(r,r))**.5]

def sync():
    if device=='cuda':torch.cuda.synchronize()

def evaluate(net,kind,data,d,m,n,ref=None):
    c,k,y,w=data
    torch.manual_seed(987)
    with torch.no_grad():
        sample(net,kind,c[:512],k[:512],m,n)
        sync()
        start=time.perf_counter()
        x=torch.cat([sample(net,kind,c[j:j+4096],k[j:j+4096],m,n) for j in range(0,len(y),4096)])
        sync()
        dt=time.perf_counter()-start
        s=torch.cat([score(a,b) for a,b in zip(x.split(2048),y.split(2048))]).cpu().numpy()
    mse=((x.mean(1)-y)/5).square().cpu().numpy()
    s=np.c_[s,mse]
    per=np.stack([means(v,d['i']) for v in s.T])
    if ref is None:return float(per[4].mean())
    pred=x.cpu().numpy()/5
    C,metrics=response(d,pred,ref)
    return dict(score=per.mean(1).tolist(),seconds=dt,response=metrics),dict(C=C,per=per,example=pred[:32])

def run(root,epochs=12,bs=4096):
    global torch,device,pool,center,chol
    import torch
    from torch import nn
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cpu':torch.set_num_threads(min(6,int(os.getenv('SLURM_CPUS_PER_TASK','2'))))
    train,val=[load(root,s) for s in ['train','val']]
    pool=bank(train)
    center=pool.mean(1,keepdim=True)
    residual=pool-center
    chol=torch.linalg.cholesky(residual.transpose(1,2)@residual/pool.size(1)).transpose(1,2)
    results=dict(device=torch.cuda.get_device_name() if device=='cuda' else 'cpu',torch=torch.__version__,seed=811)
    print(results)
    def model(kind,width):
        direct=kind in ('density','mean')
        return nn.Sequential(nn.Linear(width+(0 if direct else 3),96),nn.SiLU(),
          nn.Linear(96,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),
          nn.Linear(96,60 if kind=='density' else 2)).to(device)
    arms=[]
    for cont in [False,True]:
        tr,va=prep(train,True,cont),prep(val,False,cont)
        for kind in ['density','mean','old','jitter','noise','gaussian']:
            name=('continuous' if cont else 'group')+'_'+kind
            arms.append((name,kind,cont))
            torch.manual_seed(811)
            net=model(kind,tr[0].size(1))
            opt=torch.optim.AdamW(net.parameters(),lr=.003)
            best=np.inf
            info=results[name]=dict(history=[],parameters=sum(p.numel() for p in net.parameters()))
            start=time.perf_counter()
            for ep in range(epochs):
                torch.manual_seed(811+ep)
                for ix in torch.randperm(len(tr[0]),device=device).split(bs):
                    c,k,y,w=[v[ix] for v in tr]
                    cost=(loss(net,kind,c,k,y)*w).mean()
                    opt.zero_grad(set_to_none=True)
                    cost.backward()
                    opt.step()
                value=evaluate(net,kind,va,val,4,4)
                info['history'].append(value)
                if value<best:
                    best=value
                    info['epoch']=ep+1
                    torch.save(net.state_dict(),name+'.pt')
                print(name,ep+1,value)
            info.update(seconds=time.perf_counter()-start,updates=epochs*((len(tr[0])+bs-1)//bs),
                        sha=hashlib.sha256(Path(name+'.pt').read_bytes()).hexdigest())
            write_json(Path('training.json'),results)
    write_json(Path('fit_lock.json'),results)
    for split in ['val','test']:
        d=val if split=='val' else load(root,split)
        ref=curves(d['old'][:,0],d['y'][:,0],d['w'],d['i'],d['g'],d['j'])
        report={}
        for name,kind,cont in arms:
            data=prep(d,False,cont)
            net=model(kind,data[0].size(1))
            assert hashlib.sha256(Path(name+'.pt').read_bytes()).hexdigest()==results[name]['sha']
            net.load_state_dict(torch.load(name+'.pt',map_location=device,weights_only=True))
            for m in [4,32]:
                for n in ([1] if kind in ['mean','density'] else [1,2,4,8]):
                    tag=f'{name}_{m}_{n}'
                    report[tag],arrays=evaluate(net,kind,data,d,m,n,ref)
                    np.savez(split+tag+'.npz',**arrays)
            write_json(Path(split+'.json'),report)
            print(split,name)
    print('FIT_OK')

if __name__=='__main__':run(Path(sys.argv[2]))
