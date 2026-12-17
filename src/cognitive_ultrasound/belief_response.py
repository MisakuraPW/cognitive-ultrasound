"""Matched finite CASL response to scaling only the current observed innovation."""
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
from .belief_equation import gain, matrices
from .calibrate_report import setup, PREVIOUS
from .cross_lock import read, fetch, artifact, commit_array
from .hybrid_contract import sample
from .preparation.common import atomic_json, read_json, digest
from .provenance import sha256
from .predict_report import interval, table
from .student_protocol import report_bundle

TIMES = (3, 10, 17, 24)
ARMS = ("zero", "half", "real", "even", "odd")
FOLD = 407


def stimuli(m, y, mask):
    """Only 14 lines exist in y. even/odd use rank in sorted acquired angles."""
    idx = np.flatnonzero(mask)
    if len(idx) != 14 or y.shape != (112, 112, 1) or np.any(y[:, ~mask]):
        raise ValueError("invalid input")
    h = sample(m[..., None], mask)
    first, second = h.copy(), h.copy()
    first[:, idx[::2]] = y[:, idx[::2]]
    second[:, idx[1::2]] = y[:, idx[1::2]]
    return np.stack([h, (y+h)*.5, y, first, second]).astype(np.float32)


def same(a, b):
    if not np.array_equal(a, b):
        raise ValueError("unpaired state, key, action or measurements")


def particle(state):
    z = np.asarray(state.posterior_samples)[..., -1]
    if z.shape != (2, 112, 112) or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError("invalid posterior")
    return z


def tensors(checkpoint):
    import h5py
    with h5py.File(checkpoint/"model.weights.h5","r") as f:
        def collect(name):
            d = {}
            def add(k,obj):
                if isinstance(obj,h5py.Dataset):
                    d[k] = obj[()]
            f[name].visititems(add)
            return d
        a,b = collect("ema_network"),collect("layers/functional")
    if a.keys()!=b.keys() or len(a)!=108 or sum(x.size for x in a.values())!=1953507:
        raise ValueError("unexpected parameter groups")
    keys = sorted(a)
    return [a[k] for k in keys],[b[k] for k in keys]


def signature(arrays):
    import hashlib
    return [hashlib.sha256(str((v.shape,v.dtype.str)).encode()+v.tobytes()).hexdigest() for v in arrays]


def compare_weights(a,b):
    hashes = [signature(l) for l in (a,b)]
    if len(a)!=len(b) or any(x.shape!=y.shape for x,y in zip(a,b)):
        raise ValueError("tensor alignment")
    norm = sum(np.square(x.astype(float)).sum() for x in a)
    delta = sum(np.square(x.astype(float)-y).sum() for x,y in zip(a,b))
    return dict(tensors=len(a),parameters=sum(x.size for x in a),
                changed=sum(x!=y for x,y in zip(*hashes)),relative_l2=float(np.sqrt(delta/norm)),
                ema=digest(sorted(hashes[0])),raw=digest(sorted(hashes[1])))


def configure(model, main, archive):
    pair = model.ema_network.get_weights(), model.network.get_weights()
    stats = compare_weights(*pair)
    if stats!=archive and (any(stats[k]!=archive[k] for k in stats if k!="relative_l2")
                            or not np.isclose(stats["relative_l2"],archive["relative_l2"],rtol=1e-10)):
        raise ValueError("loaded networks do not match both archived tensor sets")
    if main:
        model.ema_network.set_weights(pair[1])
    used = model.ema_network.get_weights()
    if signature(used)!=signature(pair[int(main)]):
        raise ValueError("wrong inference tensor order")
    return dict(inference=digest(sorted(signature(used))),ordered=digest(signature(used)))


def engines(checkpoint):
    from .hybrid_casl import Official
    from .preparation.casl import Adapter
    from .delayed_casl import CONFIG
    receipt = compare_weights(*tensors(checkpoint))
    if receipt["changed"]!=108 or receipt["raw"]==receipt["ema"]:
        raise ValueError("identical subnets")
    models = []
    for main in (False,True):
        def prepare(model):
            receipt["main_run" if main else "ema_run"] = configure(model,main,base)
        base = {k:v for k,v in receipt.items() if not k.endswith("_run")}
        obj = Official.__new__(Official)
        obj.adapter = Adapter(dict(CONFIG,checkpoint=str(checkpoint)),preset_transform=prepare)
        obj.jax = obj.adapter.jax
        obj.jax.config.update("jax_default_matmul_precision","highest")
        models.append(obj)
    if receipt["main_run"]["inference"]!=receipt["raw"] or receipt["ema_run"]["inference"]!=receipt["ema"]:
        raise ValueError("network mapping")
    return models[0],models[1],receipt


def run_case(engine, x, cold, entropy, alternate=None):
    ad = engine.adapter
    ad.restore(cold)
    mask = cold["next_mask"]
    records = []
    for t in range(1, max(TIMES)+1):
        same(engine.current(), mask)
        y = sample(x[t], mask)
        if t not in TIMES:
            _, mask, _, _ = engine.step(y, mask, collect_action=True)
            continue
        parent = ad.clone()
        snapshot = ad.arrays()
        m = particle(parent).mean(0)
        ys = stimuli(m, y, mask)
        keys = [parent.seed, engine.jax.random.fold_in(parent.seed, FOLD)]
        if np.array_equal(*keys):
            raise ValueError("seed collision")
        zs, actions, newkeys = [], [], []
        for si, key in enumerate(keys):
            for j, u in enumerate(ys):
                ad.state = parent
                ad.state = replace(ad.clone(), seed=key)
                for k, arr in ad.arrays().items():
                    same(arr, key if k == "resume_seed" else snapshot[k])
                _, nxt, _, _ = engine.step(u, mask, collect_action=True)
                if nxt.sum() != 14:
                    raise ValueError("invalid action")
                same(engine.current(), nxt)
                if si == 0 and j == 2:
                    natural = ad.clone()
                    next_mask = nxt
                zs.append(particle(ad.state))
                actions.append(nxt)
                if j == 0:
                    newkeys.append(np.asarray(ad.state.seed))
                    buffer = np.asarray(ad.state.measurement_buffer.buffer)
                same(ad.state.seed, newkeys[-1])
                now = np.asarray(ad.state.measurement_buffer.buffer)
                same(now[..., :-1], buffer[..., :-1])
                same(now[..., -1], u[..., 0])
        ad.state = natural
        z = np.stack(zs)
        q = np.asarray(entropy(engine.jax.numpy.asarray(z)))
        if q.shape != (10, 112) or not np.isfinite(q).all():
            raise ValueError("entropy")
        extra = {}
        if alternate is not None:
            alt = alternate.adapter
            pairs = []
            for j in (0,2):
                alt.state = parent
                alt.state = alt.clone()
                for k, arr in alt.arrays().items():
                    same(arr,snapshot[k])
                _, raw_action, _, _ = alternate.step(ys[j],mask,collect_action=True)
                same(alt.state.seed,newkeys[0])
                if raw_action.sum()!=14:
                    raise ValueError("alternate action budget")
                pairs.append((particle(alt.state),raw_action))
            raw = np.stack([pair[0] for pair in pairs])
            if np.array_equal(raw,z[[0,2]]):
                raise ValueError("no weight effect detected")
            extra = dict(raw_f=raw.mean(1),raw_spread=abs(raw[:,0]-raw[:,1])*.5,
                         raw_scores=np.asarray(entropy(engine.jax.numpy.asarray(raw))),
                         raw_action=np.stack([pair[1] for pair in pairs]))
        records.append(dict(mask=mask, y=ys[..., 0], keys=np.stack(keys),
                            out_keys=np.stack(newkeys), prior=m,
                            f=z.mean(1).reshape(2, 5, 112, 112),
                            spread=(abs(z[:, 0]-z[:, 1])*.5).reshape(2, 5, 112, 112),
                            scores=q.reshape(2, 5, 112),
                            action=np.stack(actions).reshape(2, 5, 112),
                            **extra, **snapshot))
        mask = next_mask
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def fit_stats(v, u):
    def n(x):
        return (x*x).sum()
    d = v[:, 2]
    b = v[:, 0]
    r = d-b
    mid = v[:, 1]-b-.5*r
    cross = r-(v[:, 3]-b)-(v[:, 4]-b)
    def cosine(x,y):
        return float((x*y).sum()/max(np.sqrt(n(x)*n(y)), 1e-25))
    nd, nr = max(n(d),1e-25), max(n(r),1e-25)
    return dict(delta_mse=n(d)/d.size, response_mse=n(r)/r.size,
                baseline=n(b)/nd, response=n(r)/nd, interaction=2*(r*b).sum()/nd,
                mid=n(mid)/nr, split=n(cross)/nr,
                mid_abs=n(mid)/d.size, split_abs=n(cross)/d.size,
                d_gain=1-n(d-u)/nd, r_gain=1-n(r-u)/nr,
                d_cos=cosine(d,u), r_cos=cosine(r,u))


def seeds(a, b):
    ret = {}
    for key, x, y in (("d",a[:,2],b[:,2]),("r",a[:,2]-a[:,0],b[:,2]-b[:,0])):
        ret[key+"_seed_cos"] = (x*y).sum()/max(np.linalg.norm(x)*np.linalg.norm(y),1e-25)
        ret[key+"_seed_msd"] = ((x-y)**2).mean()
    return ret


def metrics(z, p):
    mask = z["mask"]
    idx = np.stack([np.flatnonzero(v) for v in mask])
    m = z["prior"].astype(float)
    y = z["y"][:,2].astype(float)
    u = np.stack([(y[i]-m[i])[:,k] @ gain(p,k,True) for i,k in enumerate(idx)])
    dist = abs(np.arange(112)[None,:,None]-idx[:,None,:]).min(-1)
    v = z["f"].astype(float)-m[:,None,None]
    result = {}
    for name, region in dict(full=dist>=0, free=dist>0,
                             **{"dist"+str(j):dist.clip(max=4)==j for j in range(5)}).items():
        if not region.any():
            continue
        target = u.transpose(0,2,1)[region]
        part = v.transpose(1,0,4,2,3)[:,region]
        stats = [fit_stats(a,target) for a in part]
        vals = {k: (stats[0][k]+stats[1][k])/2 for k in stats[0]}
        vals.update(seeds(*part))
        for i,s in enumerate(stats):
            vals.update({k+str(i):s[k] for k in ("d_gain","r_gain")})
        if "raw_f" in z and name in ("full","free"):
            raw_v = z["raw_f"].astype(float)-m[:,None]
            alt = raw_v.transpose(0,3,1,2)[region]
            # Only endpoints are evaluated with unaveraged weights.
            alt = alt[:,[0,0,1,0,1]]
            other = fit_stats(alt,target)
            for k in ("d_gain","r_gain","d_cos","r_cos","baseline","response","interaction",
                      "response_mse","delta_mse"):
                vals["raw_"+k] = other[k]
                vals["raw_minus_ema_"+k] = other[k]-stats[0][k]
            for k,value in seeds(part[0],alt).items():
                vals[k.replace("seed","weight")] = value
        result[name] = vals
    q = z["scores"].astype(float)
    act = z["action"]
    s = z["spread"].astype(float)
    def corr(a,b):
        a = a-a.mean(-1,keepdims=True)
        b = b-b.mean(-1,keepdims=True)
        return ((a*b).sum(-1)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1e-25)).mean()
    changes = {}
    for name,i,j in (("real_zero",(slice(None),2),(slice(None),0)),
                     ("seed_real",(0,2),(1,2)),("seed_zero",(0,0),(1,0))):
        a,b = (slice(None),*i),(slice(None),*j)
        changes[name+"_lines"] = (act[a]&act[b]).sum(-1).mean()
        changes[name+"_q"] = corr(q[a],q[b])
        changes[name+"_spread_mae"] = abs(s[a]-s[b]).mean()
        changes[name+"_spread_change"] = (s[a]-s[b]).mean()
    if "raw_f" in z:
        for j,k in enumerate(("zero","real")):
            ix = j*2
            changes["weight_"+k+"_lines"] = (act[:,0,ix]&z["raw_action"][:,j]).sum(-1).mean()
            changes["weight_"+k+"_q"] = corr(q[:,0,ix],z["raw_scores"][:,j])
            changes["weight_"+k+"_spread_mae"] = abs(s[:,0,ix]-z["raw_spread"][:,j]).mean()
    result["decision"] = changes
    return result


def main(out, data, checkpoint):
    _, _, _, info, w = setup(out, data)
    if {f.relative_to(checkpoint).as_posix():sha256(f) for f in checkpoint.rglob("*")
            if f.is_file()} != info["official"]:
        raise ValueError("weights")
    engine, alternate, weights = engines(checkpoint)
    if engine.adapter.variant["initial_step"] != 450:
        raise ValueError("expected 50 warm steps")
    from zea.agent.selection import GreedyEntropy
    selector = GreedyEntropy(14, 112, 112, 112, entropy_sigma=1)
    entropy = engine.jax.jit(lambda z: engine.jax.numpy.sum(
        selector.compute_pixelwise_entropy(z), axis=1))
    p = matrices(w)[0]["joint"]
    source = dict(weights=weights, times=TIMES, arms=ARMS, fold=FOLD, history="natural CASL",
                  revision=(out/"revision.txt").read_text().strip(),
                  gpu=engine.jax.devices()[0].device_kind, jax=engine.jax.__version__,
                  old=digest(info), precision="FP32", particles=2, warm=50)
    atomic_json(out/"source.json", source)
    rows = []
    manifest = []
    for i, name in enumerate(info["names"]):
        start = time.monotonic()
        x, cold, src = read(out.parent/PREVIOUS, data, name, info)
        dest = artifact(out, "branches", name)
        key = digest([src,source])
        z = fetch(dest,key)
        if z is None:
            z = run_case(engine,x,cold,entropy,alternate)
            commit_array(dest,z,source=key)
        same(z["mask"],z["resume_mask"][:,0,:,-1])
        same(z["keys"][:,0],z["resume_seed"])
        same(z["y"][:,2],np.stack([sample(x[t],mask)[...,0] for t,mask in zip(TIMES,z["mask"])]))
        same(z["prior"],z["resume_posterior_samples"][...,-1].mean(1))
        for region,v in metrics(z,p).items():
            rows.append(dict(case=i,region=region,**v))
        manifest.append(dict(case=i,identity=key,sha=sha256(dest)))
        print("RESPONSE",i+1,round(time.monotonic()-start,3),flush=True)
    if len(manifest)!=32:
        raise ValueError("expected 32")
    summary = {}
    for r in sorted({row["region"] for row in rows}):
        sub = [row for row in rows if row["region"]==r]
        summary[r] = {k:interval([row[k] for row in sub]) for k in sub[0]
                      if k not in ("case","region")}
    atomic_json(out/"summary.json",summary)
    table(out/"cases.csv",rows)
    table(out/"receipts.csv",manifest)
    report_bundle(out,["model_run.json","revision.txt","cases.csv","summary.json","source.json","receipts.csv"])
    atomic_json(out/"complete.json",dict(cases=32,**read_json(out/"analysis_receipt.json")))
    print("RESPONSE_OK",len(manifest),len(rows),flush=True)


if __name__=="__main__":
    main(*map(Path, sys.argv[1:]))
