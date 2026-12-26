"""E8. The same continuous marginals, three different rank pairings.
Fit entirely on training clips. A decision integrates out the future S summary.
"""
import numpy as np
from .events import Events, plan, Q, by_video, DEPTHS
from .paired import decoders, residuals

PAIRS=[('ind_log','old_log'),('old_log','new_log'),('ind_mse','old_mse'),
       ('old_mse','new_mse'),('coin','old'),('old','new'),('coin','new'),
       ('old_read','new_read')]
J=5
M=9

def partition(g,n):
    order=np.argsort(g,kind='stable')
    return np.split(order,np.cumsum(np.bincount(g,minlength=n))[:-1])

def cells(e,wide,threshold=None):
    a,b,c=np.split(e.hist,3,axis=1)
    def local(z):return .5*(z[:,::2]+z[:,1::2])
    h=local(.7*b+.3*a)
    r=c-b
    if threshold is None:
        hcut=np.quantile(h,[1/3,2/3],axis=0)
        loc=r.mean(0,dtype='d')
        scale=np.maximum(.0001,r.std(0,dtype='d'))
    else:hcut,loc,scale,_,_=threshold
    z=local(np.abs((r-loc)/scale))
    j=z[:,0]-z[:,1]
    if threshold is None:jcut=np.quantile(j,np.arange(1,J)/J)
    else:jcut=threshold[3]
    prev=sum((3**k)*np.searchsorted(hcut[:,k],h[:,k]) for k in range(2))
    new=prev*J+np.searchsorted(jcut,j)
    if not wide:
        # The split depends on the planned S at the next frame. This code is
        # used for the readout ONLY; branch selection marginalizes this code.
        # Relative to the last reading known even to the older template.
        anchors=local(e.take(1,'S',4))-local(b)
        scut=np.median(anchors,0) if threshold is None else threshold[-1]
        s=(anchors[:,0]>scut[0]).astype(int)+2*(anchors[:,1]>scut[1])
    else:
        scut=None
        s=np.zeros(e.n,dtype=int)
    return prev,new,s,(hcut,loc,scale,jcut,scut)

def rank_template(x,rng):
    """Split boundary observations fractionally. Every cell has uniform marginals."""
    n,m=x.shape
    if n<Q: raise ValueError('empty quantile')
    lo=np.empty((n,m),dtype=np.int32);hi=lo.copy()
    wt=np.zeros((n,m)); vals=np.empty((m,Q)); cuts=np.empty((m,Q-1))
    k=np.arange(n,dtype=np.int64)
    bot=k*Q//n
    frac=np.maximum(0,(k+1)*Q-(bot+1)*n)/Q
    top=np.minimum(bot+1,Q-1)
    for i in range(m):
        order=rng.permutation(n)
        order=order[np.argsort(x[order,i],kind='stable')]
        lo[order,i]=bot;hi[order,i]=top;wt[order,i]=frac
        v=x[order,i]
        cuts[i]=v[(n*np.arange(1,Q))//Q]
        vals[i]=(np.bincount(bot,v*(1-frac),minlength=Q)+np.bincount(top,v*frac,minlength=Q))*Q/n
    c=np.zeros((2,m-2,Q,Q))
    for i in range(2):
        for t in range(m-2):
            j=t+2
            for a,w in ((lo[:,i],1-wt[:,i]),(hi[:,i],wt[:,i])):
                for b,u in ((lo[:,j],1-wt[:,j]),(hi[:,j],wt[:,j])):
                    c[i,t]+=np.bincount(a*Q+b,w*u,minlength=Q*Q).reshape(Q,Q)
    # Fixed regularization fraction, equal in both learned templates, avoids log(0).
    kernel=.97*(c*Q/n)+.03/Q
    if not (np.max(abs(kernel.sum(-2)-1))<1e-8 and np.max(abs(kernel.sum(-1)-1))<1e-8):
        raise AssertionError('marginal drift')
    return kernel,vals,cuts

def observables(e,wide,dt=1):
    n=3 if wide else 1
    return np.column_stack([e.take(1,'A',n).mean(1),e.take(1,'B',n).mean(1),e.take(dt,'target')])

def tables(e,wide,seed,dt=1):
    old,new,s,level=cells(e,wide)
    ns=1 if wide else 4
    x=observables(e,wide,dt)
    old_groups=partition(old*ns+s,M*ns);new_groups=partition(new*ns+s,M*J*ns)
    rng=np.random.default_rng(seed)
    size=np.array([len(g) for g in new_groups])
    # If any S stratum has too little training support, collapse S throughout
    # that coarse history (for every J and both actions). Retain its probability.
    pooled=np.flatnonzero(size.reshape(M,J*ns).min(1)<40)
    for c in pooled:
        merge=np.flatnonzero(old==c)
        for u in range(ns):
            old_groups[c*ns+u]=merge
            for j in range(J):
                g=np.flatnonzero(new==c*J+j)
                new_groups[(c*J+j)*ns+u]=g
    actual_size=np.array([len(g) for g in new_groups])
    if actual_size.min()<40:raise ValueError(('not enough training histories',actual_size.min()))
    orig=[rank_template(x[g],rng)[0] for g in old_groups]
    w=size.reshape(-1,ns)
    w=w/w.sum(1,keepdims=True)
    for c in pooled:
        w[c*J:(c+1)*J,:]=0
        w[c*J:(c+1)*J,0]=1
    pred=[]
    for i,g in enumerate(new_groups):
        nf,sv=divmod(i,ns)
        co,v,cut=rank_template(x[g],rng)
        fixed=orig[(nf//J)*ns+sv]
        hit=np.stack([np.ones_like(co)/Q,fixed,co])
        mean=np.einsum('batij,tj->bati',hit,v[2:])
        if not np.allclose(mean.mean(-1),v[2:].mean(-1),atol=1.e-8):raise AssertionError
        pred.append((hit,mean,cut))
    kernels,means,cuts=[np.stack(p) for p in zip(*pred)]
    gain=means.var(-1).mean(-1).reshape(M*J,ns,3,2)
    d=np.sum(w[:,:,None]*(gain[:,:,:,0]-gain[:,:,:,1]),axis=1)
    # d is strictly a function of history. Neither the actual value of S nor
    # any candidate at t+1 can index the choice.
    if abs(d[:,0]).max()>1e-14:raise ValueError('independence check failed')
    return dict(level=level,kernel=kernels,mean=means,cuts=cuts,d=d,
        support=actual_size,pooled=pooled.tolist(),raw_min=int(size.min()),ns=ns,dt=dt,
        margin_error=float(np.max(np.abs(kernels.sum(-2)-1))))

def rank_bin(x,threshold,group,rng):
    edge=threshold[group]
    i=np.sum(x[:,None]>edge,axis=1)
    tied=np.sum(x[:,None]==edge,axis=1)
    return i+(rng.random(len(x))*(tied+1)).astype(int)

def actual(ev,w,m,read,seed):
    prev,new,s,_=cells(ev,w,m['level'])
    s=np.where(np.isin(prev,m['pooled']),0,s)
    g=new*m['ns']+s
    score=m['d'][new]
    take=score>0
    # Random 50/50 evaluated analytically. No hidden preference in exact ties.
    pick=np.where(score==0,.5,take.astype(float));pick[:,0]=.5
    x=observables(ev,w,m['dt'])
    rng=np.random.default_rng(seed)
    rank=np.column_stack([rank_bin(x[:,i],m['cuts'][:,i],g,rng) for i in range(x.shape[1])])
    log=np.zeros((ev.n,3,2));mse=np.zeros_like(log)
    for j in range(3):
        for a in range(2):
            for t in range(x.shape[1]-2):
                prob=m['kernel'][g,j,a,t,rank[:,a],rank[:,t+2]]
                mu=m['mean'][g,j,a,t,rank[:,a]]
                log[:,j,a]-=np.log(prob)/4
                mse[:,j,a]+=np.square(mu-x[:,t+2])/4
    data={}
    for j,b in enumerate(['ind','old','new']):
        data[b+'_log']=log[:,j].mean(1)
        data[b+'_mse']=mse[:,j].mean(1)
        data['coin' if j==0 else b]=pick[:,j]*read[:,0]+(1-pick[:,j])*read[:,1]
        # All three rules use the same updated-rank decoder for this auxiliary score.
        data[b+'_read']=pick[:,j]*mse[:,2,0]+(1-pick[:,j])*mse[:,2,1]
    data.update(switch=(take[:,1]!=take[:,2]),a_old=take[:,1],a_new=take[:,2],
                diff=np.abs(score[:,1]-score[:,2]))
    return by_video(data,ev.video)

def run_cell(where,wide,p,band):
    design=plan(p,wide);e=Events.read('train',band,design)
    tests={s:Events.read(s,band,design) for s in ('val','test')}
    fold=np.arange(len(e.lengths))%2
    np.random.default_rng(2701).shuffle(fold)
    d=decoders(e,fold[e.video])
    read={s:np.mean([residuals(t,d,k) for k in range(2)],axis=0) for s,t in tests.items()}
    info={'geometry':design,'band':DEPTHS[band],'training_events':e.n}
    out={s:{} for s in tests}
    for dt,h in ((1,'now'),(2,'next')):
        repeated={s:[] for s in tests};diag=[]
        for seed in (2708,8270):
            m=tables(e,wide,seed,dt)
            diag.append({'minimum':int(min(m['support'])),'max_err':m['margin_error'],
                         'old_groups_pooled':m['pooled'],'minimum_before_pool':m['raw_min'],
                         'd':m['d'][:,1:].tolist()})
            for s,t in tests.items():
                a,n=actual(t,wide,m,read[s][:,:,dt],seed+1)
                repeated[s].append(a)
        info[h+'_fit']=diag
        for s in tests:
            a=np.mean(repeated[s],axis=0)
            out[s][h]=a
            info[s+'_'+h]={'means':dict(zip(n,a.mean(0).tolist())),
                'ties_seeds_log_gain':[float((z[:,n.index('old_log')]-z[:,n.index('new_log')]).mean()) for z in repeated[s]]}
    return out,n,info
