"""Figure data for E7. Coordinates locked to 37,74 and samples 40..63.
Find a pair within a validation cine from legal scores, before opening its two future
frames. The illustrative pixel readout is separate from the original contrast probe.
"""
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from cognitive_ultrasound.field_mechanism import read,lock
from .events import (plan,write_json,write_rows,interp_fit,predict,stable_boot,summary,
                    features,Events,by_video,SPLIT)
from .paired import decoders,train_decisions,packet,labels

CFG=plan(37,False)
P,Q=CFG['A'][0],CFG['B'][0]
BAND=slice(40,64)
ANCHOR=[P-3,P+3,Q-3,Q+3]
TARGET=[P-1,P+1,Q-1,Q+1]
POS=sorted(set(TARGET+ANCHOR+[P,Q]))
STRENGTH=.75

def measured_depth(path):
    # Native polar dB in [0,1]. Keep only the preregistered sectors and depth window.
    a=(read(path)[:,BAND]+1.)*.5
    return a[:,:,POS]

def anchor_view(x):
    return x[:,:,[POS.index(i) for i in ANCHOR]]

def physical_context(z):
    # Symmetric 2x24-pixel anchor statistics, always before the measurement being scored.
    def each(pair):
        m=pair.mean((1,2));sd=pair.std((1,2))
        gap=(pair[:,:,0]-pair[:,:,1])
        return np.stack([m,sd,np.abs(pair[:,1:]-pair[:,:-1]).mean((1,2)),
                         np.abs(gap).mean(1),np.mean(gap*gap,1),np.mean(np.square(pair-.5),(1,2))],1)
    return np.concatenate((each(z[:,:,:2]),each(z[:,:,2:])),1)

def change(a,b):
    v=np.square(a-b).mean(1)
    return (v[:,0::2]+v[:,1::2])/2.

def design(x,t):
    """Input comprises t−2, t−1 and t. No access to t+1."""
    earlier=[];additional=[]
    for j in range(0,len(t),32768):
        time=t[j:j+32768]
        a,b,c=[anchor_view(x[time+i]) for i in (-2,-1,0)]
        earlier.append(np.column_stack((physical_context(a),physical_context(b),change(a,b))))
        additional.append(np.column_stack((physical_context(c),change(b,c))))
    earlier=np.concatenate(earlier)
    return earlier,np.column_stack((earlier,np.concatenate(additional)))

def interpolate(x,action):
    points=sorted(set(CFG['S']+CFG[action])&set(POS))
    def val(p):
        l=max(c for c in points if c<=p)
        r=min(c for c in points if c>=p)
        return x[...,POS.index(l)]*((r-p)/(r-l))+x[...,POS.index(r)]*((p-l)/(r-l))
    return np.stack([val(p) for p in TARGET],-1)

def err(x):
    y=x[:,:,[POS.index(i) for i in TARGET]]
    return np.stack([np.square(interpolate(x,h)-y) for h in ['A','B']],1)

def pixel_losses(x,t):
    return np.concatenate([err(x[t[j:j+32768]+1]).mean((2,3)) for j in range(0,len(t),32768)])

def groups(scores):
    s=scores>0
    return {'AB':s[:,0]&~s[:,1],'BA':~s[:,0]&s[:,1]}

def choose_pair(train,valid,v,t):
    # Fixed criterion. The weakest of the two predicted margins must be in that
    # direction's top quartile in the training split. Match only scores, never outcomes.
    inputs=[np.minimum(np.abs(a[:,0]),np.abs(a[:,1])) for a in (train,valid)]
    pick={};meta={}
    for direction,use in groups(train).items():
        s=np.quantile(inputs[0][use],STRENGTH)
        a=train[use&(inputs[0]>=s)]
        mean=a.mean(0); std=np.maximum(a.std(0),1e-9)
        ix=np.where(groups(valid)[direction]&(inputs[1]>=s))[0]
        dist=np.square((valid[ix]-mean)/std).sum(1)
        pick[direction]=(ix,dist)
        meta[direction]=dict(cut=float(s),center=mean.tolist(),spread=std.tolist(),
            count=len(a),valid=len(ix))
    best=None
    ia,da=pick['AB'];ib,db=pick['BA']
    for i,x in enumerate(ia):
        possible=np.flatnonzero((v[x]==v[ib])&(np.abs(t[x]-t[ib])>=5))
        if not len(possible):continue
        j=possible[np.argmin(db[possible])]
        kind=(float(da[i]+db[j]),int(x),int(ib[j]))
        if best is None or kind<best:best=kind
    if best is None:raise ValueError('no nonoverlapping matched pair')
    return np.array(best[1:]),dict(training=meta,distance=best[0])

def paired(e,score,loss,detail=None):
    a,b=score.T
    m={'past':np.where(a>0,loss[:,0],loss[:,1]),'latest':np.where(b>0,loss[:,0],loss[:,1]),'switch':(a>0)!=(b>0)}
    z,names=by_video(m,e.video)
    out=summary(z,names,None,[('past','latest')])
    for name,use in groups(score).items():
        count=np.bincount(e.video,weights=e.w*use)
        delta=(loss[:,1]-loss[:,0])*(1 if name=='BA' else -1)
        val=np.bincount(e.video,weights=e.w*use*delta)
        samples=stable_boot(val)/np.maximum(stable_boot(count),1e-10)
        r=dict(count=int(use.sum()),videos=int((count>0).sum()),fraction=float(count.mean()),
               benefit=float(val.sum()/count.sum()),ci=np.quantile(samples,[.025,.975]).tolist(),
               wins=float(np.sum(e.w*use*(delta>0))/np.sum(e.w*use)))
        if detail is not None:
            diff=err(detail[e.t[use]+1])
            r['advantage_map']=np.average(diff[:,1]-diff[:,0],axis=0,weights=e.w[use]).tolist()
            assert abs(np.mean(r['advantage_map'])*(1 if name=='BA' else -1)-r['benefit'])<1e-7
        out[name]=r
    return out

def orig_score(e,policy):
    x,xj,j,_=features(e.hist,policy['fit'])
    return np.column_stack([predict(x,policy['past'])[:,1],predict(np.column_stack((x,xj)),policy['latest'])[:,1]])

def before(e,idx,names,scores):
    local=e.t[idx]-np.cumsum(np.r_[0,e.lengths[:-1]])[e.video[idx]]
    assert e.video[idx[0]]==e.video[idx[1]]
    return dict(video_index=int(e.video[idx[0]]),t=local.tolist(),margins=scores[idx].tolist(),
                rows=idx.tolist(),split='val',order=['AB','BA'])

def showcase(base,info,names,decoder=None,e=None,ix=None):
    truth=read(base/'val'/names['val'][info['video_index']])
    t=np.array(info['t'])
    obs=truth[(t[:,None]+np.arange(-2,1)[None,:])]
    signal=(obs[:,:,:,CFG['history']]+1)*.5
    ref=(truth[t+1]+1)*.5
    future=ref[:,BAND,:][:,:,POS]
    pred=np.stack([interpolate(future,k) for k in ('A','B')],1)
    target=future[:,:,[POS.index(i) for i in TARGET]]
    arrays=dict(hist=signal,ref=ref,pixel=pred,true=target)
    if decoder is not None:
        vals=np.stack([predict(packet(e,ix,b),decoder[b,0])[:,4:8] for b in ('A','B')],1)
        actual=labels(e,ix)[:,4:8]
        order=[0,1,3,2]
        assert np.allclose(actual[:,order],target[:,:12].mean(1)-target[:,12:].mean(1),atol=5e-6)
        arrays['contrast']=vals[:,:,order]
        arrays['observed']=actual[:,order]
    return arrays

def run(dst):
    base=Path(os.environ['M27_ECHO'])
    names,_,sig=lock()
    if sig!=SPLIT:raise ValueError('switching manifests')
    ev={k:Events.read(k,1,CFG) for k in names}
    tr=ev['train'];va=ev['val']
    half=np.arange(len(tr.lengths))%2
    np.random.default_rng(2701).shuffle(half)
    f=half[tr.video]
    dec=decoders(tr,f)
    pol=train_decisions(tr,f,dec,0)
    s_train=orig_score(tr,pol)
    s_val=orig_score(va,pol)
    pair,m=choose_pair(s_train[f!=0],s_val,va.video,va.t)
    original=dict(**m,**before(va,pair,names,s_val))
    write_json(dst/'contrast_lock.json',original)
    print('contrast selection',original,flush=True)
    pics=showcase(base,original,names,dec,va,pair)
    np.savez_compressed(dst/'contrast.npz',**pics)
    results={}
    raw={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for k in ['train','val','test']:
            e=ev[k]
            sample=np.empty((sum(e.lengths),24,len(POS)),dtype='f')
            row=0
            for i,x in enumerate(pool.map(measured_depth,[base/k/n for n in names[k]],chunksize=6)):
                if len(x)!=e.lengths[i]:raise ValueError('frame count')
                sample[row:row+len(x)]=x;row+=len(x)
            for i in range(0,len(sample),32768):
                a=sample[i:i+32768]
                diff=a[:,:12].mean(1)-a[:,12:].mean(1)
                if not np.allclose(diff,e.data[i:i+len(a),POS],atol=5e-6):raise ValueError('image mismatch')
            raw[k]=sample
            print('prepared',k,row,flush=True)
    X=design(raw['train'],tr.t); L=pixel_losses(raw['train'],tr.t)
    goal=(L[:,1]-L[:,0])[:,None]
    reg=[interp_fit(z,goal,tr.w) for z in X]
    s_train=np.column_stack([predict(z,r)[:,0] for z,r in zip(X,reg)])
    del X
    entries=[]
    for kind in ['val','test']:
        e=ev[kind];a=raw[kind]
        scores=np.column_stack([predict(z,r)[:,0] for z,r in zip(design(a,e.t),reg)])
        if kind=='val':
            ids,sel=choose_pair(s_train,scores,e.video,e.t)
            choice=dict(**sel,**before(e,ids,names,scores))
            write_json(dst/'pixel_lock.json',choice)
            print('pixel selection',choice,flush=True)
            bundle=showcase(base,choice,names)
            np.savez_compressed(dst/'pixel.npz',**bundle)
        losses=pixel_losses(a,e.t)
        if kind=='val':
            expected=np.square(bundle['pixel']-bundle['true'][:,None]).mean((2,3))
            assert np.allclose(expected,losses[ids])
        results[kind]=paired(e,scores,losses,a)
        for j in range(len(e.lengths)):
            sy=(e.video==j)
            old=np.where(scores[sy,0]>0,losses[sy,0],losses[sy,1])
            new=np.where(scores[sy,1]>0,losses[sy,0],losses[sy,1])
            entries.append(dict(which=kind,index=j,events=len(old),switches=int(((scores[sy,0]>0)!=(scores[sy,1]>0)).sum()),
                                prior=float(old.mean(dtype='d')),current=float(new.mean(dtype='d'))))
        print(kind,results[kind]['means'],flush=True)
    write_rows(dst/'per_video.csv',entries)
    write_json(dst/'ok.json',dict(geometry=CFG,anchor=ANCHOR,target_order=TARGET,probe='E7 physical image readout',
                 depth=[40,64],seed=2701,commit=os.environ['M27_REV'],results=results,
                 contrast=original,pixel=choice,split=sig,frames={k:len(v.data) for k,v in ev.items()}))

if __name__=='__main__':
    import sys
    run(Path(sys.argv[2]))
