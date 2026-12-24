"""Full-clip manifest and causal acquisition studies. No teacher, test images or optimised policy."""
import csv
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "configs" / "splits"
LINES = 14
W = 112
NAMES = ("train", "val", "test")
RANKS = (1, 2, 4, 8, 16, 32, 64, 112)


def lock():
    spec = (SPLITS / "split.yaml").read_bytes()
    source = json.loads((SPLITS / "provenance.json").read_text("utf-8"))["statistics"]
    names = yaml.safe_load(spec)
    seen = set()
    for s in NAMES:
        group = names[s]
        if len(group) != source[s]["videos"] or len(set(group)) != len(group) or set(group) & seen:
            raise ValueError("duplicate or incomplete " + s)
        if any(Path(n).name != n or not n.endswith(".hdf5") for n in group):
            raise ValueError("unexpected filename")
        seen.update(group)
    return names, source, hashlib.sha256(spec).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n", "utf-8")
    os.replace(tmp, path)


def write_rows(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def read(path, meta=False):
    with h5py.File(path, "r") as f:
        a = f["data/image"]
        if len(a.shape) != 3 or a.shape[1:] != (112, 112) or len(a) < 4:
            raise ValueError((path, a.shape))
        if meta:
            return len(a)
        x = np.array(a[...], dtype=np.float32, order="C", copy=True)
    if not np.isfinite(x).all() or x.min() < -60.001 or x.max() > .001:
        raise ValueError("invalid data: " + str(path))
    x /= 30
    x += 1
    return x


def cov(x):
    z = x.reshape(-1, x.shape[-1])
    return (z.T @ z).astype(np.float64) / len(z)


def data_moments(x, seed):
    """Paired controls: measured history, true change, sparse-update and static ranks."""
    n, h, w = x.shape
    rng = np.random.default_rng(seed)
    a = rng.random((n, w)).argsort(1)[:, :LINES]
    a[0] = np.arange(0, w, w // LINES)
    m = np.zeros((n, w), bool)
    m[np.arange(n)[:, None], a] = True
    idx = np.arange(w)
    cold = np.array([np.interp(idx, a[0], row[a[0]]) for row in x[0]], np.float32)
    # At t only use reads through t-1. Unknown columns start with the cold interpolant.
    last = np.maximum.accumulate(np.where(m, np.arange(n)[:, None] + 1, 0), 0)[:-1]
    previous = np.concatenate([cold[None], x], 0).transpose(0, 2, 1)[last, idx].transpose(0, 2, 1)
    residual = x[1:] - previous
    obs = residual * m[1:, None]
    static = (x[0] - cold)[None] * ((last == 0) & m[1:])[:, None]
    half = (n - 1) // 2
    def rank90(d):
        # Time by (depth x angle), no rank estimate from a four-sample covariance.
        z = d.reshape(n - 1, -1)
        energy = np.maximum(0., np.linalg.eigvalsh(z @ z.T)[::-1])
        return int(np.searchsorted(energy.cumsum(), .9 * energy.sum())) + 1 if energy.sum() > 0 else 0
    stats = dict(clean90=rank90(np.diff(x, axis=0)), carry90=rank90(obs), static90=rank90(static),
                 motion=float(np.mean(np.diff(x, axis=0)**2)), fresh=float(np.mean(residual**2)))
    return cov(residual), cov(obs[:half]), cov(residual[half:]), stats


def inspect_one(args):
    path, split, name = args
    fn = path / split / name
    if split == "test":
        return read(fn, True), None
    x = read(fn)
    z = (x[:, ::2] + x[:, 1::2]) * .5
    # The detail band here is a measurement diagnostic, not another input to the model.
    detail = (x[:, ::2] - x[:, 1::2]) * .5
    if split == "train":
        # Same causal history as validation, no need to compute time spectra in training.
        n, _, w = z.shape
        rng = np.random.default_rng(seed_of(name))
        a = rng.random((n,w)).argsort(1)[:, :LINES]
        a[0] = np.arange(0, w, w//LINES)
        m = np.zeros((n,w), bool)
        m[np.arange(n)[:,None], a] = True
        j = np.arange(w)
        cold = np.array([np.interp(j,a[0],r[a[0]]) for r in z[0]], np.float32)
        last = np.maximum.accumulate(np.where(m, np.arange(n)[:,None]+1, 0), 0)[:-1]
        p = np.concatenate([cold[None], z],0).transpose(0,2,1)[last,j].transpose(0,2,1)
        return n, cov(z[1:]-p)
    c, prefix, tail, row = data_moments(z,seed_of(name))
    _, _, _, alternate = data_moments(z,seed_of(name,2))
    row.update(carry90_rep=alternate["carry90"], static90_rep=alternate["static90"],
               motion_high=float(np.mean(np.diff(detail,axis=0)**2)))
    return len(x), (c,prefix,tail,row)


def seed_of(name, repeat=1):
    return int(hashlib.sha256((str(repeat)+"/"+name).encode()).hexdigest()[:15],16)


def quadratic(c, budget=LINES):
    """E[(e_j - K_j M e)^2 | j missing]; mask independent of history for this probe."""
    n = len(c)
    p = budget/(n-1)
    q = p*(budget-1)/(n-2)
    return p*c, q*c+(p-q)*np.diag(c.diagonal())


def risk(k, c, budget=LINES):
    a,b = quadratic(c, budget)
    k = k.copy()
    np.fill_diagonal(k, 0.)
    return float((np.trace(c)-2*np.sum(k*a)+np.sum((k@b)*k))/len(c))


def dense(c):
    a,b = quadratic(c)
    # Solve the per-target constrained systems with a single Schur correction.
    inv = np.linalg.inv(b+np.eye(len(b))*max(1.e-12,1.e-5*np.mean(b.diagonal())))
    k = a@inv
    k -= (k.diagonal()/inv.diagonal())[:,None]*inv
    np.fill_diagonal(k, 0.)
    return k


def local(c, radius):
    a,b = quadratic(c)
    offsets = [i for i in range(-radius,radius+1) if i]
    design = np.array([np.eye(len(c),k=i) for i in offsets])
    flat = design.reshape(len(design), -1)
    h = flat@(design@b).reshape(len(design),-1).T
    f = flat@a.ravel()
    w = np.linalg.solve(h+np.eye(len(h))*1e-10,f)
    return np.tensordot(w,design,axes=1), dict(zip(offsets,w.tolist()))


def adapt(train, observed):
    # Inverse-probability first-half cross-moments from measured innovations only.
    p = LINES/W
    q = p*(LINES-1)/(W-1)
    estimate = observed/q
    np.fill_diagonal(estimate, observed.diagonal()/p)
    vals,basis = np.linalg.eigh((estimate+estimate.T)*.5)
    estimate = (basis*np.maximum(0,vals))@basis.T
    return .75*train+.25*estimate


def study(out, train, val):
    shared, weights = local(train,4)
    broad, _ = local(train,12)
    full = dense(train)
    rows = []
    for i,(n,(_,observed,c,stats)) in enumerate(val):
        k = dense(adapt(train,observed))
        u,d,v = np.linalg.svd(k-full,full_matrices=False)
        row = dict(case=i,frames=n,**stats,carry=float(np.trace(c)/W),
                   local4=risk(shared,c),local12=risk(broad,c),shared=risk(full,c))
        for r in RANKS:
            row["prefix"+str(r)] = risk(full+(u[:,:r]*d[:r])@v[:r], c)
        rows.append(row)
    write_rows(out/"mechanism.csv",rows)
    summary = {k:float(np.mean([row[k] for row in rows])) for k in rows[0] if k!="case"}
    paired = {}
    for name,reference in [("local4","carry"),("local12","local4"),("shared","local4")]+[
            ("prefix"+str(r),"shared") for r in RANKS]:
        delta = np.array([v[reference]-v[name] for v in rows])
        rng=np.random.default_rng(812)
        boot=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(1)
        paired[name]=dict(reference=reference,mse_reduction=float(delta.mean()),
                          ci95=np.quantile(boot,[.025,.975]).tolist(),wins=int((delta>0).sum()))
    write_json(out/"mechanism.json",dict(mean=summary,kernel=weights,paired=paired,
               probe="Causal last read; post-prefix expected low-band MSE over all 14-line subsets. Not an FM posterior.",
               seed="SHA256(repeat/name)",adapt_mix=.25,units="equal video averages in [-1,1]"))
    print("P1_RESULT",summary,flush=True)


def main(out,data,workers):
    names, limits, digest=lock()
    manifest={}
    train=np.zeros((W,W))
    val=[]
    with ProcessPoolExecutor(workers) as pool:
        for s in NAMES:
            rows = []
            for i,(n,result) in enumerate(pool.map(inspect_one,[(data,s,k) for k in names[s]],chunksize=3)):
                rows.append(n)
                if s=="train":
                    train+=result
                if s=="val":
                    val.append((n,result))
                if (i+1)%500==0:
                    print("P1_READ",s,i+1,sum(rows),flush=True)
            if sum(rows)!=limits[s]["frames"] or len(rows)!=len(names[s]):
                raise ValueError("unexpected cohort "+s)
            manifest[s]=rows
    write_json(out/"lengths.json",dict(split=digest,lengths=manifest))
    study(out,train/len(names["train"]),val)
    write_json(out/"complete.json",dict(split=digest,frames={s:sum(v) for s,v in manifest.items()}))
    print("FIELD_OK mechanism",flush=True)


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
