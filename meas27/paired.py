"""E7. Prespecified two-way split by video for branch readout and choice."""
import numpy as np
from .events import (Events, calibrated, plan, interp_fit, predict, features, by_video,
                     summary, NAMES, DEPTHS, vmean)
TARGETS=('late','now','next','rest')
PAIRS=[('geometry','past'),('past','latest'),('geometry','latest'),('past','innovation'),
       ('placebo','latest'),('past','placebo')]
def packet(e,chunk,branch):
    def get(k,dt=1):
        return e.data[(e.t[chunk]+dt)[:,None],e.plan[k]].astype(np.float64)
    z=get(branch); center=z[:,0:1] if z.shape[1]==1 else z[:,1:2]
    history=get('history',0)
    reads=np.column_stack([get('S'),z])
    return np.column_stack([e.hist[chunk,:8],history,reads,
                            np.abs(history[:,:4]-e.hist[chunk,4:8]),
                            np.abs(reads),center*history[:,:4]])

def labels(e,chunk):
    def get(k,dt=1):
        return e.data[(e.t[chunk]+dt)[:,None],e.plan[k]].astype(np.float64)
    return np.column_stack([get('target',i) for i in (0,1,2)]+[get('other_hidden')])

def decoders(e,fold):
    # Read identical histories and exactly S plus one of A or B.
    models={}
    for branch in ('A','B'):
        sums=[]
        for s in e.blocks():
            x=packet(e,s,branch); y=labels(e,s)
            m=np.column_stack([np.ones(len(x)),x])
            if not sums:sums=[np.zeros((m.shape[1],m.shape[1]+y.shape[1])) for _ in range(2)]
            for k in range(2):
                ix=fold[s]==k
                sums[k]+=(m[ix].T*e.w[s][ix])@np.column_stack([m[ix],y[ix]])
        for k in range(2):
            gram=sums[k][:,:m.shape[1]]
            reg=np.maximum(gram.diagonal()[1:]-gram[0,1:]**2/gram[0,0],1e-7)
            gram[1:,1:]+=np.diag(.002*reg)
            models[branch,k]=np.linalg.solve(gram,sums[k][:,m.shape[1]:])
    return models

def residuals(e,d,k):
    vals=[]
    for s in e.blocks():
        y=labels(e,s)
        z=[]
        for branch in ('A','B'):
            err=np.square(predict(packet(e,s,branch),d[branch,k])-y)
            losses=[err[:,a:a+4].mean(1) for a in (0,4,8)]+[err[:,12:].mean(1)]
            z.append(np.column_stack(losses))
        vals.append(np.stack(z,axis=1))
    return np.concatenate(vals)

def train_decisions(e,fold,d,k):
    use=fold!=k
    xc,xj,j,fit=features(e.hist[use])
    w=e.w[use]
    losses=residuals(e,d,k)[use]
    diff=losses[:,1]-losses[:,0]
    x=np.column_stack((xc,xj))
    now=interp_fit(x,diff,w)
    old=interp_fit(xc,diff,w)
    jonly=interp_fit(np.column_stack([xc,j]),diff,w)
    return {'fit':fit,'past':old,'latest':now,'innovation':jonly,
            'geometry':np.average(diff,axis=0,weights=w),
            'cuts':np.quantile(predict(x,now),np.arange(1,10)/10,axis=0),
            'strata':np.quantile(predict(xc,old),np.arange(1,10)/10,axis=0)}

def eval_decisions(e,policy,losses,h,seed):
    xc,xj,j,_=features(e.hist,policy['fit'])
    d=losses[:,1,h]-losses[:,0,h]
    past=predict(xc,policy['past'])[:,h]
    advance=predict(np.column_stack([xc,xj]),policy['latest'])[:,h]
    # Shuffle only the incremental contribution to the predicted preference,
    # within fixed bands of past preference. No access to outcomes.
    rnd=np.random.default_rng(seed); group=np.searchsorted(policy['strata'][:,h],past)
    extra=advance-past
    placebo=past.copy()
    for g in np.unique(group):
        ix=np.flatnonzero(group==g)
        placebo[ix]+=extra[rnd.permutation(ix)]
    advs={'geometry':np.broadcast_to(policy['geometry'][h],len(d)),'past':past,'latest':advance,
          'innovation':predict(np.column_stack([xc,j]),policy['innovation'])[:,h],'placebo':placebo}
    decisions={a:z>0 for a,z in advs.items()}
    risk={a:np.where(take,losses[:,0,h],losses[:,1,h]) for a,take in decisions.items()}
    if not np.allclose(risk['latest'],np.where(-advance<0,losses[:,0,h],losses[:,1,h])):
        raise ValueError('label swap')
    to_a=decisions['latest']&~decisions['past']
    to_b=~decisions['latest']&decisions['past']
    risk.update(always_a=losses[:,0,h],always_b=losses[:,1,h],
        rate_old=decisions['past'],rate_new=decisions['latest'],switch=to_a|to_b,
        switch_a=to_a,switch_b=to_b,benefit_a=d*to_a,benefit_b=-d*to_b)
    arr,names=by_video(risk,e.video)
    bins=calibrated(policy['cuts'][:,h],advance,d,e.video,e.w) if h==1 else []
    return arr,names,bins

def run_cell(where,wide,p,band):
    cfg=plan(p,wide); info={}; models=[]
    e=Events.read('train',band,cfg)
    nvid=len(e.lengths)
    vid_folds=np.arange(nvid)%2
    np.random.default_rng(2701).shuffle(vid_folds)
    fold=vid_folds[e.video]
    dec=decoders(e,fold)
    for k in range(2):models.append(train_decisions(e,fold,dec,k))
    out={}
    for s in ('val','test'):
        ev=Events.read(s,band,cfg)
        loss=[residuals(ev,dec,k) for k in range(2)]
        out[s]={}
        for h,tag in enumerate(TARGETS):
            cross=[]; bins=[]; scores=[]
            for k in range(2):
                a,n,b=eval_decisions(ev,models[k],loss[k],h,27+p+100*band+k)
                cross.append(a)
                bins.append(b)
                scores.append(float((a[:,n.index('past')]-a[:,n.index('latest')]).mean()))
            a=np.mean(cross,axis=0)
            out[s][tag]=a
            info[s+'_'+tag]={'mean':dict(zip(n,a.mean(0).tolist())),'two_deltas':scores,'bins':bins}
    info.update(geometry=cfg,band=DEPTHS[band],training_events=e.n)
    return out,n,info
