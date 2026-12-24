"""Isolate the spectrum introduced by a sparse current read, keeping its prior fixed.

For the reference experiment each warm mask is sampled independently of its
unobserved innovation. The counterfactual expectation integrates all masks
of that size for this one update, never retroactively changes the history.
"""
import hashlib
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from .field_mechanism import LINES,W,lock,write_rows,write_json,seed_of
from .field_controls import image,trace
from .field_spectrum import cross_energy,spectra,r90,DIMS,angular_stats

LABELS=("motion","before","integrated","observed","corrected")
PHASES=("early","middle","late","warm")


def restricted_second_moment(c,b):
    """E[M e e' M] for uniform sample of b different lines. Zero outside the mask."""
    w=c.shape[-1]
    if c.shape[-2]!=w or w<2 or not isinstance(b,int) or b<1 or b>w:
        raise ValueError("invalid measurement budget")
    gamma=(b-1)/(w-1)
    return (b/w)*(gamma*c+(1.-gamma)*(np.eye(w)*c))


def correction(e,m,k):
    """A single correction. Newly read coordinates must match exactly."""
    y=e*m
    return y + (~m)*(y@k.T)


def grams(x):
    return (x.transpose(0,2,1)@x)/x.shape[1]


def compress(x):
    t=len(x)
    return x.reshape(t,7,8,W).mean(2,dtype=np.float64).transpose(1,0,2)


def all_moments(x,seed,k,axes=None):
    e,m,*_=trace(x,seed)
    d=compress(np.diff(x,axis=0))
    r=compress(e)
    chosen=m[None]
    measured=r*chosen
    proposed=correction(r,chosen,k)
    assert np.all((proposed-measured)*chosen==0)
    terms=[]
    if len(x)<33:raise ValueError("need the full video")
    for i,j in ((0,7),(7,31),(31,len(x)-1),(0,len(x)-1)):
        c=grams(r[:,i:j])
        terms.append(np.stack((grams(d[:,i:j]),c,restricted_second_moment(c,LINES),
                               grams(measured[:,i:j]),grams(proposed[:,i:j]))))
    raw=np.stack(terms)
    if axes is None:return raw
    # Use the same pre-projection and summation order as the first experiment.
    # An eigenspace boundary late in the spectrum can rotate under roundoff.
    direct=np.stack((angular_stats(np.diff(x,axis=0),axes)[1],
                     angular_stats(m[:,None]*e,axes)[1]),axis=1)
    q=np.eye(W)-axes@axes.transpose(0,2,1)
    np.testing.assert_allclose(direct,q@raw[:,[0,3]]@q,rtol=1.e-10,atol=2.e-12)
    return np.concatenate((raw,direct),axis=1)


def group(task):
    src,items,k,axes=task
    aggregate=None
    frames=0
    for index,name in items:
        x=image(src,"val",name)
        q=all_moments(x,seed_of(name),k,axes)
        if aggregate is None:
            aggregate=np.zeros((2,*q.shape),dtype=np.float64)
        aggregate[index%2]+=q
        frames+=len(x)
    return frames,aggregate


def shared(a,b):
    return cross_energy(a,b)+cross_energy(b,a)


def family(a,b,which):
    """Evaluate each basis on another group, and compare on common pre-read axes."""
    if a.shape!=b.shape or a.shape[:2]!=(len(PHASES),len(LABELS)):
        raise ValueError("mismatched sets")
    rows=[]
    for j,cut in enumerate(PHASES):
        left=a[j]
        right=b[j]
        power=shared(left,right)
        best=spectra(left+right).sum(-2)
        fixed=(cross_energy(np.broadcast_to(left[1],left.shape),right)
               +cross_energy(np.broadcast_to(right[1],right.shape),left))
        for i,name in enumerate(LABELS):
            magnitude=power[i].sum()
            np.testing.assert_allclose([fixed[i].sum(),best[i].sum()],magnitude,rtol=1.e-8,atol=1.e-12)
            if magnitude<=0:raise ValueError("empty band")
            per=spectra(left[i]+right[i])
            moment_ratio=float(np.mean(per.sum(-1)**2/(per**2).sum(-1).clip(1.e-30)))
            row=dict(space=which,phase=cut,source=name,r90=r90(power[i]),
                     pooled=r90(best[i]),moment_ratio=moment_ratio,
                     power=float(magnitude/(W*left.shape[-3])))
            for size in DIMS:
                row[f"general{size}"]=float(power[i,:size].sum()/magnitude)
                row[f"same{size}"]=float(fixed[i,:size].sum()/magnitude)
            rows.append(row)
    return rows


def compute(matrices,axes):
    matrices=np.asarray(matrices)
    a,b=matrices[:,:,:len(LABELS)]
    q=np.eye(W)-axes@axes.transpose(0,2,1)
    ph=[]
    for j in range(len(PHASES)):
        c=a[j]+b[j]
        # Independent of how strong the cross-column relationships were before a read.
        np.testing.assert_allclose(c[2],restricted_second_moment(c[1],LINES),rtol=1.e-8,atol=1.e-12)
        before,expected,observed=c[1:4]
        before_norm=np.linalg.norm(before*(1.-np.eye(W)))
        if before_norm<=0:raise ValueError("no angular dependence")
        def directional(y):
            off=before*(1.-np.eye(W))
            return float(np.sum(off*y)/(before_norm**2)/(LINES/W))
        flat=expected*(W/LINES)
        np.testing.assert_allclose(directional(expected),(LINES-1)/(W-1),rtol=1.e-9)
        # This majorization statement is for the full space BEFORE projection.
        tail=spectra(before).cumsum(-1)-spectra(flat).cumsum(-1)
        if tail.min()<-1.e-8*max(1.,abs(before).sum()):
            raise ArithmeticError("ordering violation")
        ph.append(dict(phase=PHASES[j],factor=directional(expected),empirical=directional(observed),
                       total_ratio=float(np.trace(observed,axis1=-1,axis2=-2).sum()/
                                         np.trace(expected,axis1=-1,axis2=-2).sum())))
    qa,qb=q@a@q,q@b@q
    if matrices.shape[2]==len(LABELS)+2:
        for j,v in enumerate((qa,qb)):
            original=matrices[j,:,len(LABELS):]
            np.testing.assert_allclose(v[:,[0,3]],original,rtol=1.e-10,atol=2.e-12)
            v[:,[0,3]]=original
    return family(a,b,"raw")+family(qa,qb,"orthogonal"),ph


def main(out,data,nproc):
    names,reference,digest=lock()
    basis=list(out.parent.glob("spectrum-*/complete.json"))
    mech=list(out.parent.glob("mechanism-*/complete.json"))
    if len(basis)!=1 or len(mech)!=1:
        raise RuntimeError("one complete pair of references required")
    path=basis[0].parent/"basis.npz"
    with np.load(path,allow_pickle=False) as z:
        if str(z["signature"])!=digest:raise ValueError("wrong split")
        axes=z["axes"]
        np.testing.assert_allclose(axes.transpose(0,2,1)@axes,np.broadcast_to(np.eye(2),(7,2,2)),atol=1.e-8)
    if json.loads(mech[0].read_text())["split"]!=digest:
        raise ValueError("kernel source split")
    weights=json.loads((mech[0].parent/"mechanism.json").read_text())["kernel"]
    if set(map(int,weights))!=set(range(-4,5))-{0}:raise ValueError("kernel")
    k=sum(v*np.eye(W,k=int(i)) for i,v in weights.items())
    total=0
    arrays=None
    val=list(enumerate(names["val"]))
    jobs=[(data,val[i:i+20],k,axes) for i in range(0,len(val),20)]
    with ProcessPoolExecutor(nproc) as pool:
        for t,mat in pool.map(group,jobs):
            if arrays is None:arrays=np.zeros_like(mat)
            arrays+=mat
            total+=t
            print("SUMMED",total,flush=True)
    if total!=reference["val"]["frames"] or len(val)!=500:raise ValueError("coverage")
    np.save(out/"pooled-sums.npy",arrays,allow_pickle=False)
    rows,check=compute(arrays,axes)
    for r in rows:r["power"]/=len(val)
    prev=json.loads((basis[0].parent/"spectrum.json").read_text())
    table={r["object"]:r for r in prev["profile"]}
    max_delta=0.
    for r in rows:
        if r["space"]!="orthogonal" or r["source"] not in ("motion","observed"):continue
        key=("truth_" if r["source"]=="motion" else "held_")+r["phase"]
        if r["r90"]!=table[key]["estimated_r90"]:raise ValueError("mismatched history")
        for size in DIMS:
            name=f"general{size}"
            max_delta=max(max_delta,abs(r[name]-table[key][name]))
            np.testing.assert_allclose(r[name],table[key][name],rtol=1.e-8,atol=1.e-9)
    result=dict(split=digest,source=basis[0].parent.name,reference=mech[0].parent.name,
                frames=total,cases=len(val),rows=rows,observed=check,kernel=weights,reference_max_delta=max_delta,
                basis=hashlib.sha256(path.read_bytes()).hexdigest())
    write_rows(out/"spectrum.csv",rows)
    write_json(out/"result.json",result)
    write_json(out/"complete.json",dict(split=digest,frames=total,cases=len(val),
               result_sha=hashlib.sha256((out/"result.json").read_bytes()).hexdigest()))
    print("MASK_LAW",[(r["space"],r["source"],r["r90"]) for r in rows if r["phase"]=="warm"],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
