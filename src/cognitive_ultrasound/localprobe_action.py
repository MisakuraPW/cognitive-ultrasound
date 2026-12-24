"""Thirteen common measurements, eight alternative fourteenth lines.
Only past values feed the ranking. Both targets are scored separately.
"""
import sys,json
from pathlib import Path
import numpy as np
from .localprobe_fit import load
from .localprobe_data import L,B,means,ci,predict,write_json

def features(d):
    h=d['history'].astype(float)*5
    a=d['z'][:,1:2]*5
    return np.c_[np.ones(len(h)),h,a,h*h,h*a,a*a,h*h[:,-1:]]

def ridge(x,y,w):
    return np.linalg.solve((x.T*w)@x+np.eye(x.shape[1])*.25,(x.T*w)@y)

def events(d,site,cuts=None):
    # Spatially weighted pooling uses actual values from all 13 common lines.
    weight=1/(1+abs(np.array(B)-[49,70][site]))**2
    z=np.c_[d['now'][:,:13]@(weight/weight.sum()),d['now'][:,13:]]
    if cuts is None:cuts=np.quantile(z,[1/3,2/3],axis=0)
    bins=(z>cuts[0]).astype(int)+(z>cuts[1])
    g=d['g']*3+bins[:,0]
    return np.c_[g,g[:,None]*3+bins[:,1:]],cuts

def posterior(train,d,idx,q,site):
    k,cuts=events(train,site)
    l,_=events(d,site,cuts)
    y=train['y'][idx,site].astype(float)
    w=train['w'][idx]
    target=d['y'][q,site].astype(float)
    scores=[]
    for a,b in zip(k[idx].T,l[q].T):
        mu=np.bincount(a,w*y)/np.bincount(a,w)
        scores.append(np.stack([predict(y,w,a,target,b),(mu[b]-target)**2],1))
    s=np.stack(scores,2)
    return s[:,:,:1]-s[:,:,1:]

def fit(train):
    x=features(train)
    w=train['w']
    obs=train['now'][:,13:]
    labels=np.empty((len(x),5,len(L)))
    for fold in range(2):
        q=train['i']%2==fold
        idx=~q
        assert not np.intersect1d(train['i'][q],train['i'][idx]).size
        pred=x[q]@ridge(x[idx],obs[idx],w[idx])
        labels[q,0]=(pred-obs[q])**2
        for s in range(2):
            labels[q,1+2*s:3+2*s]=posterior(train,train,idx,q,s)
    labels=labels[:,:5].copy()
    beta=ridge(x,labels.reshape(len(x),-1),w)
    fixed=np.average(labels,axis=0,weights=w)
    return beta,fixed

def evaluate(train,d,beta,fixed,split,root):
    x=features(d)
    pred=(x@beta).reshape(len(x),5,len(L))
    hard=pred[:,0].argmax(1)
    i=d['i']
    rows=np.arange(len(i))
    results={}
    for s in range(2):
        gain=posterior(train,d,slice(None),slice(None),s)
        for r in range(2):
            k=1+2*s+r
            y=gain[:,r]
            key=['crps','mse'][r]+str(s)
            policy=pred[:,k].argmax(1)
            f=fixed[k].argmax()
            per=np.stack([means(v,i) for v in y.T])
            residual=y-fixed[k]
            def order(z):return z.argsort(1).argsort(1)-3.5
            def rank(z):return float(means((order(z)*order(y)).mean(1)/5.25,i).mean())
            a,b,c=[means(v,i) for v in (y[rows,hard],y[rows,policy],y[:,f])]
            results[key]=dict(fixed=int(L[f]),angles=per.mean(1).tolist(),
                train_fixed=fixed[k].tolist(),hard=ci(a),benefit=ci(b),constant=ci(c),
                benefit_minus_hard=ci(b-a),benefit_minus_fixed=ci(b-c),
                hard_minus_fixed=ci(a-c),candidate_48_minus_45=ci(per[0]-per[1]),
                hard_rank=rank(pred[:,0]),benefit_rank=rank(pred[:,k]),
                change=float(means(policy!=f,i).mean()),
                residual_within_video_var=float(np.mean([np.mean(means(v*v,i)-means(v,i)**2) for v in residual.T])))
            examples={}
            for label in ['median','worst']:
                v=int(np.load(root/(split+label+'.npz'))['video'])
                examples[label]=y[i==v]
                examples[label+'pre']=pred[i==v,k]
                examples[label+'hard']=pred[i==v,0]
            np.savez(split+key+'.npz',per=per,hard=a,benefit=b,constant=c,**examples)
    write_json(Path(split+'.json'),results)
    print(split,results['crps0'])

def run(root):
    tr=load(root,'train')
    beta,fixed=fit(tr)
    np.savez('lock.npz',beta=beta,fixed=fixed,L=L,B=B)
    for s in ['val','test']:evaluate(tr,load(root,s),beta,fixed,s,root)
    print('ACTION_OK')

if __name__=='__main__':run(Path(sys.argv[2]))
