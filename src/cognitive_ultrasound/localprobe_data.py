"""Frozen two-lag event probe. All coordinates zero-based."""
import sys, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .field_mechanism import lock, read, write_json

U=[49,70]
B=[5,12,15,23,31,39,42,57,62,78,89,96,106]
L=[48,45,34,55,64,69,75,91]
A=B+L+U
grid=np.linspace(-1,1,201)
assert len(set(A))==len(A) and len(B)==13

def extract(x):
    return (x[:,40:52,A].mean(1)-x[:,52:64,A].mean(1))*.5

def video(p):
    return extract(read(p))

def design(x,site,mode):
    k=13+([1,6] if mode=='guard' else [0,5])[site]
    h=x[:,site-2 if mode=='past' else k]
    return np.stack((h[1:-1],h[1:-1]-h[:-2],x[2:,k]),1)

def groups(z,c):
    return (z[:,0]>c[0])*2+(z[:,1]>c[1]),np.searchsorted(c[2:],z[:,2])

def ci(a):
    a=np.asarray(a)
    r=np.random.default_rng(811)
    return [float(a.mean()),*np.quantile(a[r.integers(len(a),size=(2000,len(a)))].mean(1),[.025,.975]).tolist()]

def means(x,i):
    return np.bincount(i,weights=x)/np.bincount(i)

def ecdf(x,w,q,score=False):
    ix=x.argsort()
    x=x[ix].astype(float)
    w=w[ix]/w.sum()
    p=np.r_[0,w.cumsum()]
    j=x.searchsorted(q,'right')
    if not score:return p[j]
    m=np.r_[0,(w*x).cumsum()]
    return q*(2*p[j]-1)+m[-1]-2*m[j]-np.sum(w*(x*p[:-1]-m[:-1]))

def predict(x,w,k,y,l):
    s=np.empty(len(y))
    for a in np.unique(l):
        t=k==a
        assert t.any()
        s[l==a]=ecdf(x[t],w[t],y[l==a],True)
    return s

def curves(old,y,w,i,g,j):
    def f(x,k):
        return np.array([ecdf(x[k==a],w[k==a],grid) for a in range(k.max()+1)])
    k=g*3+j
    p=np.bincount(k,w).reshape(4,3)
    p/=p.sum(1,keepdims=True)
    a,b,d=f(old,g),f(y,g),f(y,k).reshape(4,3,-1)
    err=abs((p[:,:,None]*d).sum(1)-b).max()
    assert err<1e-8
    return dict(F0=a,Fm=b,Fp=d,Fcur=f(y,j),D=b-a,C=d-b[:,None],p=p,error=err,
                support=np.array([np.unique(i[k==v]).size for v in range(12)]))

def check():
    x=np.random.default_rng(3).normal(size=(10,112,112))
    for s in range(2):
        for m in ['main','past','guard']:
            a=design(extract(x),s,m)
            z=x.copy()
            z[4:,:,U]=999
            if m!='past':z[:,:,U]=999
            np.testing.assert_equal(a[:3],design(extract(z),s,m)[:3])
            z[4:]=99
            np.testing.assert_equal(a[:3,:2],design(extract(z),s,m)[:3,:2])
    np.testing.assert_allclose(ecdf(np.array([0,1]),np.ones(2),np.array([0,.5,2]),True),[.25,.25,1.25])

def run(root):
    check()
    names,stats,sha=lock()
    refs={}
    out={}
    for split in ['train','val','test']:
        paths=[root/split/n for n in names[split]]
        with ProcessPoolExecutor(7) as pool:
            clips=list(pool.map(video,paths,chunksize=8))
        n=np.array(list(map(len,clips)))
        assert n.sum()==stats[split]['frames']
        print(split,len(n),n.sum())
        i=np.repeat(np.arange(len(n)),n-2)
        w=1./(n[i]-2)
        y=np.concatenate([x[2:,-2:] for x in clips])
        old=np.concatenate([x[1:-1,-2:] for x in clips])
        np.savez(split+'.npz',x=np.concatenate(clips),n=n)
        result=out[split]={}
        for site in range(2):
            for mode in ['main','guard','past']:
                key=mode+str(site)
                z=np.concatenate([design(x,site,mode) for x in clips])
                if split=='train':
                    c=np.r_[np.median(z[:,:2],0),np.quantile(z[:,2],[1/3,2/3])]
                    refs[key]=c,old[:,site],y[:,site],w,*groups(z,c)
                c,o,t,u,h,l=refs[key]
                g,j=groups(z,c)
                r=y[:,site]
                d=curves(old[:,site],r,w,i,g,j)
                halves=[curves(*[v[i%2==a] for v in (old[:,site],r,w,i,g,j)]) for a in range(2)]
                noise=(halves[0]['C']-halves[1]['C'])/2
                summary=result[key]=dict(cuts=c.tolist(),support=d['support'].tolist(),mix=float(d['error']),
                    C2=float(np.mean(d['C']**2)*2),noise2=float(np.mean(noise**2)*2))
                extra={}
                if split!='train':
                    scores=np.stack([means(predict(v,u,k,r,b),i) for v,k,b in
                        [(o,h,g),(t,h,g),(t,3*h+l,3*g+j),(t,l,j)]])
                    a,b,e,f=scores
                    summary.update(scores=scores.mean(1).tolist(),time=ci(a-b),obs=ci(b-e),history=ci(f-e))
                    ix=np.r_[0,np.cumsum(n-2)[:-1]]
                    jj=j[ix].copy()
                    rng=np.random.default_rng(811)
                    for group in range(4):
                        mask=g[ix]==group
                        jj[mask]=rng.permutation(jj[mask])
                    summary['shuffle_first']=ci(predict(t,u,3*h+l,r[ix],3*g[ix]+jj)-predict(t,u,3*h+l,r[ix],3*g[ix]+j[ix]))
                    extra['scores']=scores
                    if key=='main0':
                        order=(b-e).argsort()
                        for label,v in [('median',order[len(n)//2]),('worst',order[0])]:
                            x=read(paths[v])
                            np.savez(split+label+'.npz',frame=x[len(x)//2],mm=x[:,:,U[0]],video=v)
                np.savez(split+key+'.npz',**d,**extra,noise=noise,grid=grid,
                         counts=np.bincount(i*12+3*g+j,minlength=len(n)*12).reshape(-1,12))
                print(key,summary.get('obs'))
        write_json(Path('summary.json'),out)
        if split=='train':
            write_json(Path('locked.json'),dict(split=sha,U=U,B=B,L=L,train=result))
    write_json(Path('ready.json'),{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path('.').glob('*') if p.suffix in ['.npz','.json']})

if __name__=='__main__':run(Path(sys.argv[1]))
