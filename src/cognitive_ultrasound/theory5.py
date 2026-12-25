"""E5. Video-balanced empirical laws of hidden regions. No fitted network."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from .localprobe_data import A as COLUMNS, B as BASE, lock, read, write_json

SEED = 51226
READY = "59f1ed03a142ce03f42d341be61a4d203b732d5e8af8467be0bc1bfddffa84b9"
CACHE_REV = "e35afa1f9a7b27d89e5ddd99d9b755e0cf8d71bc"
BANDS = ((40, 52, 64), (16, 28, 40), (64, 76, 88), (44, 50, 56), (28, 52, 76))
# Level, difference and current cuts use pooled training quantiles like localprobe.
RULE = dict(max_marginal_tv=.04, min_interaction_tv=.02, min_train_videos=200,
            min_eval_videos=30, min_effective_ratio=.5, min_half_cos=.5, noise_factor=2.,
            bootstrap=2000, seed=SEED, half_repeats=12, min_a_videos=20)


@dataclass(frozen=True)
class Probe:
    name: str
    obs: int
    a: int
    b: int
    lag: int = 0
    extra: int = -1
    band: int = 0
    other_band: int = 0
    radius: int = 0
    background: int = 0

    def hidden(self):
        cols = [self.a, self.b] + ([self.extra] if self.extra >= 0 else [])
        return sorted({j for col in cols for j in range(col-self.radius, col+self.radius+1)})

    def spec(self):
        common = BASE[:self.background]
        hidden = self.hidden()
        assert 0 <= min(hidden) and max(hidden) < 112 and self.lag in (0,1)
        assert self.obs not in common and not set(hidden).intersection([self.obs,*common])
        assert self.background in (0,12,13) and not (self.radius and self.background)
        return dict(**asdict(self), common=common, hidden=hidden,
                    gap=min(abs(i-j) for i in [self.obs,*common] for j in hidden),
                    separation=abs(self.a-self.b))


def designs(arm):
    probes = []
    if arm == "reference":
        for k,(o,a,b,guard) in enumerate(((48,49,70,45),(69,70,49,75))):
            probes.extend((Probe(f"main{k}",o,a,b),Probe(f"guard{k}",guard,a,b),
                           Probe(f"same_next{k}",o,a,a,1),Probe(f"cross_next{k}",o,a,b,1),
                           Probe(f"add_O{k}",o,a,b,background=13),
                           Probe(f"add_A{k}",o,a,b,background=12)))
    elif arm == "regions":
        for k,(a,b) in enumerate(((49,70),(28,49),(87,66))):
            sign = 1 if a<b else -1
            for gap in (1,4,10):
                o = a-gap*sign
                probes.extend((Probe(f"near{k}_g{gap}",o,a,a+sign),
                               Probe(f"far{k}_g{gap}",o,a,b),
                               Probe(f"triple{k}_g{gap}",o,a,a+sign,extra=a+2*sign)))
        for j in range(1,len(BANDS)):
            probes.extend((Probe(f"depth{j}",45,49,70,band=j,other_band=j),
                           Probe(f"cross_depth{j}",45,49,70,other_band=j)))
        for r in (1,3):
            probes.extend((Probe(f"wide{r}",39,49,70,radius=r),
                           Probe(f"wide_time{r}",39,49,70,1,radius=r)))
    else:
        raise ValueError(arm)
    for p in probes:
        p.spec()
    return probes


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()


def region_index(probes):
    keys = set()
    for p in probes:
        keys.add((p.band,p.obs,0))
        keys.add((p.band,p.a,p.radius))
        keys.add((p.other_band,p.b,p.radius))
        if p.extra >= 0:
            keys.add((p.band,p.extra,0))
    return sorted(keys)


def extract_region(args):
    path,keys = args
    x = read(path)
    features = []
    for band,col,r in keys:
        lo,mid,hi = BANDS[band]
        local = x[:,:,col-r:col+r+1]
        features.append(.5*(local[:,lo:mid].mean((1,2))-local[:,mid:hi].mean((1,2))))
    return np.stack(features,1)


def acquire(arm,split,root,cache,names,stats,manifest,probes):
    if arm=="reference":
        if digest(cache/"ready.json")!=READY or (cache/"revision").read_text().strip()!=CACHE_REV:
            raise ValueError("localprobe receipt")
        receipt = json.loads((cache/"ready.json").read_text())
        for name in ("locked.json",split+".npz"):
            if digest(cache/name)!=receipt[name]:
                raise ValueError(name)
        old = json.loads((cache/"locked.json").read_text())
        if old["split"]!=manifest or old["B"]+old["L"]+old["U"]!=COLUMNS:
            raise ValueError("incompatible localprobe")
        with np.load(cache/(split+".npz")) as z:
            n,x = z["n"],z["x"]
        keys = [(0,j,0) for j in COLUMNS]
    else:
        keys = region_index(probes)
        with ProcessPoolExecutor(5) as pool:
            clips = list(pool.map(extract_region,((root/split/name,keys) for name in names),chunksize=6))
        n = np.array(list(map(len,clips)))
        x = np.concatenate(clips)
    if (len(n)!=len(names) or n.sum()!=stats["frames"] or n.min()<4
            or x.shape!=(n.sum(),len(keys)) or not np.isfinite(x).all()):
        raise ValueError("incomplete fold")
    return n,{key:x[:,i] for i,key in enumerate(keys)}


def align(n,fields,p):
    p.spec()
    eligible = n-2-p.lag
    vid = np.repeat(np.arange(len(n)),eligible)
    w = 1./eligible[vid]
    t = np.arange(len(vid))+vid*(2+p.lag)+2
    o = fields[p.band,p.obs,0]
    z = [o[t-1],o[t-1]-o[t-2],o[t]]
    if p.background:
        z.append(np.stack([fields[0,j,0][t] for j in BASE[:p.background]],1).mean(1))
    y = [fields[p.band,p.a,p.radius][t],fields[p.other_band,p.b,p.radius][t+p.lag]]
    if p.extra>=0:
        y.append(fields[p.band,p.extra,0][t])
    return vid,w,np.stack(z,1),np.stack(y,1)


def thresholds(z,y):
    return dict(history=np.median(z[:,:2],0).tolist(),obs=np.quantile(z[:,2],[1/3,2/3]).tolist(),
                base=float(np.median(z[:,3])) if z.shape[1]>3 else None,
                hidden=np.quantile(y,[1/3,2/3],axis=0).T.tolist())


def codes(z,y,c):
    h = 2*(z[:,0]>c["history"][0])+(z[:,1]>c["history"][1])
    if c["base"] is not None:
        h += 4*(z[:,3]>c["base"])
    j = np.searchsorted(c["obs"],z[:,2])
    bins = np.stack([np.searchsorted(q,v) for q,v in zip(c["hidden"],y.T,strict=True)],1)
    key = bins @ (3**np.arange(y.shape[1]-1,-1,-1))
    return 3*h+j,key


def div(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=np.asarray(b)!=0)


def normalize(x,axis=-1):
    return div(x,x.sum(axis,keepdims=True))


def before(a):
    """Pool O within the exact same preceding context, then broadcast."""
    return np.repeat(a.reshape(-1,3,*a.shape[1:]).sum(1),3,axis=0)


def pair(q):
    return q.reshape(len(q),3,3,-1).sum(-1)


def dependence(q):
    p = pair(q)
    return p-p.sum(1,keepdims=True)*p.sum(2,keepdims=True)


def triple(q):
    t = q.reshape(-1,3,3,3)
    a,b,c = (t.sum(tuple(i for i in (1,2,3) if i!=j),keepdims=True) for j in (1,2,3))
    return t-a*t.sum(1,keepdims=True)-b*t.sum(2,keepdims=True)-c*t.sum(3,keepdims=True)+2*a*b*c


def tv(x):
    return np.abs(x).reshape(len(x),-1).sum(1)/2


def beyond(x):
    # Project out the single bilinear direction on the ordinal 0,1,2 grid.
    axis = np.outer([-1.,0.,1.],[-1.,0.,1.])
    cov = (x*axis).sum((1,2))
    return cov,x-cov[:,None,None]*axis/4


def contrasts(weight):
    pre,post = normalize(before(weight)),normalize(weight)
    d = dependence(post)-dependence(pre)
    cov,res = beyond(d)
    change = pair(post)-pair(pre)
    out = dict(pre=pre,post=post,interaction=d,ordinal_cov_change=cov,beyond_linear=res,
               tv_A=tv(change.sum(2)),tv_B=tv(change.sum(1)),tv_joint=tv(post-pre),
               tv_interaction=tv(d),tv_beyond=tv(res))
    if post.shape[1]==27:
        delta = triple(post)-triple(pre)
        out.update(three_way=delta,tv_three_way=tv(delta))
    return out


def tables(k,key,vid,w,y,size):
    width = 3**y.shape[1]
    def count(values):
        return np.bincount(k*width+key,values,minlength=size*width).reshape(size,width)
    freq = count(w)
    mass = np.bincount(vid*size+k,w,minlength=(vid[-1]+1)*size).reshape(-1,size)
    def weighted(v):
        return np.bincount(k,w*v,minlength=size)
    a,b = y[:,:2].astype(float).T
    moment = np.stack([weighted(x) for x in (a,b,a*a,b*b,a*b)],1)
    def stats(m,s):
        e = div(m,s[:,None])
        return np.column_stack((e,e[:,4]-e[:,0]*e[:,1]))
    out = contrasts(freq)
    out.update(counts=count(None),weighted=freq,frames=count(None).sum(1),
               videos=(mass>0).sum(0),effective=div(mass.sum(0)**2,(mass**2).sum(0)),
               moments_post=stats(moment,freq.sum(1)),moments_pre=stats(before(moment),before(freq).sum(1)),
               per_video_mass=mass)
    out["cov_change"] = out["moments_post"][:,-1]-out["moments_pre"][:,-1]
    av = key//(width//3)
    support = np.bincount((vid*size+k)*3+av,minlength=len(mass)*size*3).reshape(-1,size,3)
    out["a_videos"] = (support>0).sum(0)
    out["a_frames"] = support.sum(0)
    out["o_probability"] = div(freq.sum(1),before(freq).sum(1))
    # Independently split entire videos from this same fold. Divide a half difference
    # by two to approximate full-sample noise, not a null permutation of frames.
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(RULE["half_repeats"]):
        left = count(w*(rng.permutation(len(mass))<len(mass)//2)[vid])
        right = np.maximum(freq-left,0.)
        samples.append([contrasts(g) for g in (left,right)])
    for label in ("interaction","beyond_linear","three_way"):
        if label not in out:
            continue
        half = np.array([[h[label] for h in sample] for sample in samples])
        noise = (half[:,0]-half[:,1])/2
        out[label+"_noise_tv"] = np.array([tv(x) for x in noise])
        out[label+"_halves"] = half
        u,v = half.reshape(len(samples),2,size,-1).transpose(1,0,2,3)
        out[label+"_cos"] = div((u*v).sum(-1),np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1))
    return out


def supported(x,train):
    cut = RULE["min_train_videos"] if train else RULE["min_eval_videos"]
    return ((x["videos"]>=cut)&(x["effective"]>=cut*RULE["min_effective_ratio"])
            &(x["a_videos"].min(1)>=RULE["min_a_videos"]))


def select(x):
    return (supported(x,True)&(np.maximum(x["tv_A"],x["tv_B"])<=RULE["max_marginal_tv"])
            &(x["tv_interaction"]>=RULE["min_interaction_tv"])
            &(x["tv_interaction"]>=RULE["noise_factor"]*np.median(x["interaction_noise_tv"],0))
            &(np.median(x["interaction_cos"],0)>=RULE["min_half_cos"]))


def unchanged_odds(pre,post):
    """Same old positive odds ratios, new observed margins. No refit on evaluation."""
    t = pre.copy()
    for _ in range(250):
        t = normalize(t,2)*post.sum(2,keepdims=True)
        t = normalize(t,1)*post.sum(1,keepdims=True)
        if np.max(np.abs(t.sum(2)-post.sum(2)))<1.e-10:
            break
    if not np.allclose(t.sum(2),post.sum(2),atol=1.e-8):
        raise ArithmeticError("margin matching")
    return t


def forecasts(train):
    # One total pseudo-video shared uniformly over categories, for scores only.
    w = train["weighted"]
    new = normalize(w+1/w.shape[1])
    old = normalize(before(w)+1/w.shape[1])
    p,q = pair(old),pair(new)
    fixed = unchanged_odds(p,q)
    return dict(old=old,new=new,fixed=fixed)


def score_lookup(f):
    p,q = pair(f["old"]),pair(f["new"])
    marginal = np.broadcast_to(q.sum(1,keepdims=True),q.shape)
    new = normalize(q)
    def brier(prob):
        return 1+(prob*prob).sum(-1,keepdims=True)-2*prob
    def bscore(prob):
        return brier(prob).reshape(len(q),9)
    # Orthogonal contributions to joint quadratic-score gain against fixed odds.
    # Individual components are signed contrasts, never used as probabilities.
    mid = (q+f["fixed"])/2
    delta = q-f["fixed"]
    _,high = beyond(delta)
    def contribution(x):
        return 2*(x-(x*mid).sum((1,2),keepdims=True)).reshape(len(q),9)
    return dict(odds_joint=contribution(delta),odds_linear=contribution(delta-high),
                odds_beyond=contribution(high),obs_joint=brier(f["old"])-brier(f["new"]),
                obs_A=brier(p.sum(2))-brier(q.sum(2)),
                obs_B=brier(p.sum(1))-brier(q.sum(1)),
                read_A_for_B=bscore(marginal)-bscore(new),
                obs_given_A=bscore(normalize(p))-bscore(new),
                updated_odds=bscore(normalize(f["fixed"]))-bscore(new),
                joint_vs_product=brier((q.sum(2,keepdims=True)*marginal).reshape(-1,9))-brier(q.reshape(-1,9)),
                conditional_bits=np.log2(new/marginal).reshape(len(q),9))


def interval(x):
    if len(x)==0:
        return None
    rng = np.random.default_rng(SEED)
    samples = x[rng.integers(len(x),size=(RULE["bootstrap"],len(x)))].mean(1)
    return [float(x.mean()),*np.quantile(samples,[.025,.975]).tolist()]


def evaluate(k,key,vid,train,report,selected,f):
    width = f["new"].shape[1]
    ab = key//(width//9)
    a,b = ab//3,ab%3
    out = {}
    summary = {}
    for subset,keep in (("all",np.ones(len(k),bool)),("stable",selected[k]),
                        ("supported",supported(train,True)[k])):
        videos = vid[keep]
        n = np.bincount(videos,minlength=vid[-1]+1)
        valid = n>0
        result = dict(videos=int(valid.sum()),frames=int(keep.sum()),
                      low_support=bool(valid.sum()<RULE["min_eval_videos"]))
        out[subset+"_n"] = n
        for name,look in score_lookup(f).items():
            idx = {"obs_joint":key,"obs_A":a,"obs_B":b}.get(name,ab)
            delta = look[k[keep],idx[keep]]
            v = div(np.bincount(videos,delta,minlength=len(n)),n)
            out[subset+"_"+name] = v
            result[name] = interval(v[valid])
        summary[subset] = result
    # Per-context confirmation and calibration from independent evaluation videos.
    delta = report["interaction"].reshape(len(selected),-1)
    direction = train["interaction"].reshape(len(selected),-1)
    out["alignment"] = div((direction*delta).sum(1),np.linalg.norm(direction,axis=1)*np.linalg.norm(delta,axis=1))
    out["conditional_B_train"] = normalize(pair(f["new"]))
    out["conditional_B_eval"] = normalize(pair(report["post"]))
    out["fixed_odds_B_train"] = normalize(f["fixed"])
    out["calibration_tv"] = np.abs(out["conditional_B_train"]-out["conditional_B_eval"]).sum(2)/2
    out["calibration_valid"] = ((report["a_videos"]>=RULE["min_a_videos"])
                                &supported(report,False)[:,None]&supported(train,True)[:,None])
    return out,summary


def examples(vid,k,key,z,y,n,size):
    # One deterministic real event per video and up to three distinct videos per cell.
    ix = np.r_[0,np.flatnonzero(np.diff(vid))+1]
    first = []
    for cell in range(size):
        pool = np.flatnonzero(k==cell)
        if len(pool):
            first.extend(pool[np.r_[0,np.flatnonzero(np.diff(vid[pool]))+1][:3]])
    rows = np.union1d(ix,np.asarray(first,dtype=int))
    t = rows-np.r_[0,np.cumsum(n)[:-1]][vid[rows]]+2
    return dict(sample_video=vid[rows],sample_frame=t,sample_cell=k[rows],sample_bin=key[rows],
                sample_observed=z[rows],sample_hidden=y[rows])


def analyze(p,n,fields,split,folder):
    vid,w,z,y = align(n,fields,p)
    train = split=="train"
    size = 24 if p.background else 12
    if train:
        c = thresholds(z,y)
    else:
        c = json.loads((folder/"cuts.json").read_text())
    k,key = codes(z,y,c)
    stats = tables(k,key,vid,w,y,size)
    if not np.isclose(stats["weighted"].sum(),len(n)) or stats["frames"].sum()!=len(vid):
        raise ValueError("missing or duplicated frames")
    stats["supported"] = supported(stats,train)
    if train:
        selected = select(stats)
        f = forecasts(stats)
        write_json(folder/"cuts.json",c)
        np.savez(folder/"frozen.npz",selected=selected,**f)
        summary = {}
    else:
        with np.load(folder/"frozen.npz") as f, np.load(folder/"train.npz") as ref:
            selected = f["selected"]
            extra,summary = evaluate(k,key,vid,ref,stats,selected,f)
            stats.update(extra)
            stats["replicated"] = (selected & stats["supported"] & (stats["alignment"]>0)
                                   & (np.maximum(stats["tv_A"],stats["tv_B"])<=RULE["max_marginal_tv"])
                                   & (stats["tv_interaction"]>=RULE["min_interaction_tv"])
                                   & (stats["tv_interaction"]>=RULE["noise_factor"]*
                                      np.median(stats["interaction_noise_tv"],0)))
        summary["replicated_cells"] = np.flatnonzero(stats["replicated"]).tolist()
    eligible = n-2-p.lag
    stats.update(examples(vid,k,key,z,y,eligible,size))
    np.savez(folder/(split+".npz"),eligible=eligible,selected=selected,**stats)
    return dict(eligible=int(eligible.sum()),videos=len(n),selected_cells=np.flatnonzero(selected).tolist(),
                low_support_cells=np.flatnonzero(~stats["supported"]).tolist(),**summary)


def comparisons(arm,folder,split):
    if arm=="reference":
        pairs = [(f"main{i}",f"guard{i}") for i in range(2)]
        pairs += [(f"same_next{i}",f"cross_next{i}") for i in range(2)]
    else:
        pairs = [(f"near{i}_g{g}",f"far{i}_g{g}") for i in range(3) for g in (1,4,10)]
        pairs += [(f"far{i}_g1",f"far{i}_g10") for i in range(3)]
    contrasts = {}
    for a,b in pairs:
        with np.load(folder/a/(split+".npz")) as left,np.load(folder/b/(split+".npz")) as right:
            np.testing.assert_array_equal(left["eligible"],right["eligible"])
            contrasts[a+" minus "+b] = {m:interval(left["all_"+m]-right["all_"+m])
                for m in ("read_A_for_B","updated_odds","obs_joint","odds_beyond","conditional_bits")}
    return contrasts


def run(arm,root,cache,out,rev):
    names,stats,manifest = lock()
    assert [len(names[s]) for s in ("train","val","test")]==[6985,500,500]
    probes = designs(arm)
    plan = dict(arm=arm,revision=rev,manifest=manifest,bands=BANDS,rule=RULE,
                cache_receipt=READY if arm=="reference" else None,designs=[p.spec() for p in probes])
    write_json(out/"protocol.json",plan)
    for p in probes:
        (out/p.name).mkdir()
    frozen = {}
    for split in ("train","val","test"):
        if split!="train":
            for rel,sha in frozen.items():
                if digest(out/rel)!=sha:
                    raise ValueError("changed frozen protocol")
        n,fields = acquire(arm,split,root,cache,names[split],stats[split],manifest,probes)
        print("LOADED",split,len(n),n.sum(),flush=True)
        np.save(out/(split+"_lengths.npy"),n)
        summary = {}
        for p in probes:
            folder = out/p.name
            summary[p.name] = analyze(p,n,fields,split,folder)
            if arm=="reference" and split=="train" and p.name.startswith(("main","guard")):
                expected = json.loads((cache/"locked.json").read_text())["train"][p.name]["cuts"]
                cuts = json.loads((folder/"cuts.json").read_text())
                np.testing.assert_allclose(cuts["history"]+cuts["obs"],expected,atol=1e-8)
            print("E5",split,p.name,summary[p.name]["eligible"],flush=True)
        write_json(out/(split+".json"),summary)
        if split!="train":
            write_json(out/(split+"_pairs.json"),comparisons(arm,out,split))
        del fields
        if split=="train":
            frozen = {str(path.relative_to(out)):digest(path)
                      for path in sorted(out.rglob("*")) if path.is_file()}
            write_json(out/"locked.json",frozen)
        if split=="val":
            write_json(out/"pretest.json",dict(lock=digest(out/"locked.json"),
                       validation=digest(out/"val.json"),revision=rev))
    write_json(out/"complete.json",dict(revision=rev,arm=arm,split=manifest,
               files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob("*")) if p.is_file()}))
    print("THEORY5_OK",arm,rev,flush=True)


if __name__=="__main__":
    arm,root,cache,out,rev = sys.argv[1:]
    run(arm,Path(root),Path(cache),Path(out),rev)
