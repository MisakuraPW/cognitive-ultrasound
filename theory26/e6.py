"""Distribution transfer with disjoint reference and update banks; no neural predictor."""
from common import *
from e2 import Law

U=(np.arange(1025)+.5)/1025
ENC=['reading','innovation','standardized']
LEVEL=['shared','prior','space','history','local','other_angle']
STEPS=['translation','affine','quantile']

def stats(v,w):
    t=w/w.sum()
    mu=float(t@v)
    return mu,max(1.e-7,float(np.sqrt(t@((v-mu)**2))))

def encode(z,g,bank):
    m=np.asarray(bank['measurement'])
    pred,scale=m[g].T
    return np.stack((z[:,2],z[:,2]-pred,(z[:,2]-pred)/scale),1)

def fit_site(arg):
    s,plus,c=arg
    z,i,w,_,y=rows(load('train'),s)
    g,_=event(z,c,plus)
    k=8 if plus else 4
    A=i%2==0
    H=np.arange(k)
    ref=[]
    for h in H:
        sel=(g==h)&A
        assert sel.any()
        ref.append(stats(z[sel,2],w[sel]))
    bank=dict(measurement=np.array(ref))
    obs=encode(z,g,bank)
    cuts=np.stack([np.array(c[2:4]),*[np.quantile(obs[A,j],[1/3,2/3]) for j in (1,2)]])
    # In both designs the raw J thresholds remain identical to localprobe.
    bank['cuts']=cuts
    a=[]
    b=[]
    q=[]
    support_rows=[]
    templates=[]
    for h in H:
        mask=g==h
        left=mask&A
        right=mask&~A
        assert right.any()
        prior=Law(y[left],w[left])
        origin=Law(y[right],w[right])
        qp=prior.q(U)
        qo=origin.q(U)
        a.append(qp)
        b.append(qo)
        support_rows.append(dict(h=int(h),prior=support(i[left],w[left]),origin=support(i[right],w[right])))
        for e in range(3):
            j=np.searchsorted(cuts[e],obs[mask,e])
            jx=np.flatnonzero(mask)
            for r in range(3):
                ix=jx[j==r]
                bi=ix[~A[ix]]
                supported=support(i[bi],w[bi])
                direct=support(i[ix],w[ix])
                # Empty cells never borrow any observation from a held-out video.
                lookup=Law(y[ix],w[ix]).q(U) if len(ix) else qp
                q.append(lookup)
                after=Law(y[bi],w[bi]).q(U) if len(bi) else qo
                templates.append(after)
                support_rows.append(dict(h=int(h),e=e,j=r,update=supported,lookup=direct,
                                         mass=float(w[bi].sum()/w[~A].sum())))
    bank.update(prior=np.stack(a),origin=np.stack(b),lookup=np.array(q).reshape(k,3,3,-1),
                update=np.array(templates).reshape(k,3,3,-1))
    return bank,support_rows

def code(site,h,prior_bin,plus,level):
    t,r,d=SITES[site]
    if level=='shared':return ()
    if level=='prior':return (prior_bin,)
    if level=='space':return (prior_bin,t-r)
    if level=='history':return (prior_bin,t-r,h)
    if level=='local':return (site,h)
    if level=='other_angle':return (t,)
    raise ValueError(level)

def fit(plus,m,p):
    k=8 if plus else 4
    with ProcessPoolExecutor(min(6,NCPU)) as pool:
        sites=list(pool.map(fit_site,[(s,plus,c) for s,c in enumerate(m['cuts'])]))
    bank={key:np.stack([a[key] for a,b in sites]) for key in sites[0][0]}
    write_json(p/'train_support.json',[b for a,b in sites])
    prior,origin,update=[bank[name] for name in ('prior','origin','update')]
    mean=prior.mean(-1)
    sd=prior.std(-1)
    sd0=np.maximum(origin.std(-1),1.e-7)
    pm=(mean>np.median(mean))*2+(sd>np.median(sd))
    # Standardized quantile displacements, plus separate location/scale summaries.
    shift=(update-origin[:,:,None,None,:])/sd0[:,:,None,None,None]
    dm=shift.mean(-1)
    ds=update.std(-1)/sd0[:,:,None,None]
    weight=np.zeros(dm.shape)
    for s,(_,records) in enumerate(sites):
        for r in records:
            if 'e' in r and not r['update']['low']:
                weight[s,r['h'],r['e'],r['j']]=r['mass']
    indices=list(np.ndindex(len(SITES),k))
    result=np.zeros((len(LEVEL),len(SITES),k,3,3,len(U)+2))
    counts=np.zeros(result.shape[:-1],int)
    for l,level in enumerate(LEVEL):
        labels=[code(s,h,pm[s,h],plus,level) for s,h in indices]
        for (s,h),label in zip(indices,labels):
            use=[q for q,a in zip(indices,labels) if (a!=label if level=='other_angle' else a==label)]
            I,J=np.array(use).T
            raw=weight[I,J]
            denom=raw.sum(0)
            normalized=raw/np.maximum(denom,1.e-20)
            result[l,s,h,:,:,0]=(normalized*dm[I,J]).sum(0)
            result[l,s,h,:,:,1]=np.where(denom>0,(normalized*ds[I,J]).sum(0),1.)
            result[l,s,h,:,:,2:]=(normalized[...,None]*shift[I,J]).sum(0)
            counts[l,s,h]=(raw>0).sum(0)
    pack(p/'bank.npz',**bank,pm=pm,transfer=result,counts=counts,u=U)

def move(base,params):
    loc=base.mean()
    scale=base.std()
    shifted=base+scale*params[0]
    affine=loc+scale*params[0]+(base-loc)*params[1]
    q=base+scale*params[2:]
    return [shifted,affine,np.sort(q)],float(np.mean(np.diff(q)<0))

def risk(q,y):
    n=len(q)
    ix=np.searchsorted(q,y,'right')
    acc=np.r_[0.,q.cumsum()]
    return y*(2*ix/n-1)+(acc[-1]-2*acc[ix])/n-q@(2*np.arange(n)+1-n)/n**2

def evaluate(arg):
    s,plus,c,split,p=arg
    with np.load(p/'bank.npz') as data:
        bank={k:data[k][s] for k in ('measurement','cuts','prior','lookup')}
        params=data['transfer'][:,s]
        counts=data['counts'][:,s]
    z,i,w,_,y=rows(load(split),s)
    g,_=event(z,c,plus)
    obs=encode(z,g,bank)
    predicted={}
    metadata=[]
    per_cell=[]
    profiles=[]
    k=len(bank['prior'])
    num=int(i.max())+1
    for h in range(k):
        m=g==h
        if not m.any():continue
        q0=bank['prior'][h]
        predicted.setdefault('prior',np.zeros(num))[:] += np.bincount(i[m],w[m]*risk(q0,y[m]),minlength=num)
        # This empirical baseline is an audit target only. Never used in move() for forecasts.
        actual_prior=Law(y[m],w[m]).q(U)
        for e,name in enumerate(ENC):
            j=np.searchsorted(bank['cuts'][e],obs[:,e])
            for r in range(3):
                sel=m&(j==r)
                ix=i[sel]
                ww=w[sel]
                yy=y[sel]
                mass=float(ww.sum()/num)
                support0=support(ix,ww)
                metadata.append(dict(h=h,encoding=name,j=r,mass=mass,**support0))
                if not len(ix):continue
                target=Law(yy,ww).q(U)
                lookup=bank['lookup'][h,e,r]
                def add(key,q):
                    value=risk(q,yy)
                    predicted.setdefault(key,np.zeros(num))[:] += np.bincount(ix,ww*value,minlength=num)
                add(name+'_lookup',lookup)
                profiles.append((h,e,r,actual_prior,target,q0,lookup))
                for l,level in enumerate(LEVEL):
                    predictions,cross=move(q0,params[l,h,e,r])
                    # Non-deployable check: start from the observed group prior of this fold.
                    diagnostic,_=move(actual_prior,params[l,h,e,r])
                    signal=np.mean((target-actual_prior)**2)
                    for step,q,diag in zip(STEPS,predictions,diagnostic):
                        key=name+'_'+level+'_'+step
                        add(key,q)
                        diff=q-q0
                        truth=target-actual_prior
                        per_cell.append(dict(site=s,h=h,j=r,key=key,mass=mass,low=support0['low'],
                            contributing_cells=int(counts[l,h,e,r]),crossing=cross if step=='quantile' else 0.,
                            signal=float(signal),error=float(np.mean((diff-truth)**2)),
                            dot=float(np.mean(diff*truth)),pred_energy=float(np.mean(diff**2)),
                            endpoint=float(np.mean((q-target)**2)),diagnostic_only=float(np.mean((diag-target)**2))))
    path=p/split
    write_json(path/f's{s}_support.json',metadata)
    write_rows(path/f's{s}_motion.csv',per_cell)
    pack(path/f's{s}_quantiles.npz',cell=np.array([v[:3] for v in profiles]),
         empirical_and_predicted=np.stack([v[3:] for v in profiles]),u=U)
    pack(path/f's{s}_video.npz',**predicted)
    return num,len(i)

def summarize(p,split):
    path=p/split
    scores={}
    motion={}
    import csv
    for s in range(len(SITES)):
        with np.load(path/f's{s}_video.npz') as data:
            for k in data.files:scores.setdefault(k,[]).append(data[k])
        with (path/f's{s}_motion.csv').open() as f:
            for r in csv.DictReader(f):
                a=motion.setdefault(r['key'],np.zeros(8))
                a+=float(r['mass'])*np.array([float(r[k]) for k in
                   ['signal','error','diagnostic_only','endpoint','dot','pred_energy']]+
                   [float(r['low']=='True'),float(int(r['contributing_cells'])==0)])/len(SITES)
    rows=[]
    avg={k:np.mean(v,0) for k,v in scores.items()}
    pack(path/'video.npz',**avg)
    for key,v in avg.items():
        enc=key.split('_')[0]
        item=dict(key=key,crps=ci(v),improvement=ci(avg['prior']-v))
        if key!='prior':item['excess_over_table']=ci(v-avg[enc+'_lookup'])
        if key in motion:
            signal,error,diag,end,dot,power,low,missing=motion[key]
            prefix,step=key.rsplit('_',1)
            item.update(signal=signal,residual=error,diagnostic_residual=diag,endpoint=end,
                share=1-error/signal if signal else None,diagnostic_share=1-diag/signal if signal else None,
                cosine=dot/np.sqrt(signal*power) if signal*power else None,low_mass=low,identity_mass=missing,
                over_translation=ci(avg[prefix+'_translation']-v),over_affine=ci(avg[prefix+'_affine']-v),
                over_shared=ci(avg[enc+'_shared_'+step]-v),
                over_reading=ci(avg[key.replace(enc+'_','reading_',1)]-v))
        rows.append(item)
    write_json(path/'summary.json',rows)

def run():
    for split in ['val','test']:
        root,m=protocol('e6',split)
        for plus in (False,True):
            p=root/('public' if plus else 'single')
            p.mkdir(exist_ok=True)
            if split=='val':
                fit(plus,m,p)
                write_json(p/'bank_lock.json',dict(sha=digest(p/'bank.npz'),enc=ENC,levels=LEVEL,steps=STEPS))
            assert digest(p/'bank.npz')==json.loads((p/'bank_lock.json').read_text())['sha']
            (p/split).mkdir(exist_ok=True)
            with ProcessPoolExecutor(min(6,NCPU)) as pool:
                coverage=list(pool.map(evaluate,[(s,plus,c,split,p) for s,c in enumerate(m['cuts'])]))
            assert all(list(v)==[m['coverage'][split][k] for k in ['videos','valid']] for v in coverage)
            summarize(p,split)
            print(split,plus,coverage[0],flush=True)
        write_json(root/(split+'.ok'),dict(coverage=coverage))
    complete(root,dict(rev=m['rev'],coverage=m['coverage'],sites=len(SITES)))

if __name__=='__main__':run()
