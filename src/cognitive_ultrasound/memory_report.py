"""Frozen history bottleneck. Test cases are never read. No Torch imports here."""
import sys
from pathlib import Path
import numpy as np

from .belief_lock import locked, bind, TEACHER, VAL, WEIGHT
from .cross_lock import artifact, fetch, read, plan
from .preparation.common import atomic_json, read_json, digest
from .predict_report import table, interval
from .speedbench import fingerprint, measurements
from .student_protocol import report_bundle
from .provenance import sha256

FULL=(112,112)
ARMS=[FULL]+[p for k in (28,56,84) for p in ((k,112),(112,k),(k,k))]
CHECK=[FULL,(56,112),(56,56)]
BACK=['m%d_d%d'%p for p in CHECK]


def setup(out,data):
    _, base, c, v=locked(out,data)
    ident, full, tail=plan()
    names=tail[-32:]
    if ident!=c["cohort"] or set(names)&set(v['cases']+c['groups']['train']+c['groups']['test']):
        raise ValueError("cohort overlap")
    info=dict(teacher=TEACHER, f0=WEIGHT, old_validation=VAL, names=names, cap=64,
              order=digest(names), prior_validation_intersection=[], delay1885012_overlap=32,
              revision=(out/'revision.txt').read_text().strip(), seed=c["seed"],
              official=c["official"], precision="fp32", data=c["data"],
              fm=[list(p) for p in ARMS], backend=BACK, backend_noise="online",
              fm_noise=["online","alternate"], fixed="f0 online uncompressed",
              files={n:fingerprint(data/'val'/n) for n in names})
    bind(out,info)
    return base, info


def backend_metrics(x,arms):
    ref=arms[BACK[0]]
    for k,r in arms.items():
        if not np.array_equal(r["keys"],ref["keys"]):
            raise ValueError("DPS noise mismatch")
        rows=[]
        for t in range(1,len(x)):
            m=r['masks'][t]
            free=~(m|ref['masks'][t])
            im=r['images'][t]
            row=measurements(x[t],im,np.broadcast_to(m[None,:,None],im.shape))
            row.update(common=float(abs(im-x[t])[:,free].mean()),
                       d_common=float((abs(im-x[t])-abs(ref['images'][t]-x[t]))[:,free].mean()),
                       seconds=float(r['step_s'][t-1]))
            rows.append(row)
        yield k,{**{s:float(np.mean([r[s] for r in rows])) for s in rows[0]},
                 'late_psnr':float(np.mean([r['psnr'] for r in rows[-16:]]))}


def aggregate(rows):
    # Average the two FM noise draws inside each case before case bootstrap.
    groups={}
    for row in rows:
        g=groups.setdefault(row['arm'],{})
        g.setdefault(row['case'],[]).append(row)
    out={}
    for arm,g in groups.items():
        count=1 if arm.startswith('casl/') else 2
        if any(len(v)!=count for v in g.values()):
            raise ValueError("incomplete seed pairing")
        vals={}
        for k in next(iter(g.values()))[0]:
            if k in ('case','arm','seed'):
                continue
            x=[np.mean([r[k] for r in pair]) for pair in g.values()]
            vals[k]=dict(**interval(x),p95=float(np.quantile(x,.95)),lower=int((np.array(x)<0).sum()))
        out[arm]=vals
    return out


def report(out,data,phase):
    _, info=setup(out,data)
    names=info['names'][:2] if phase=='pilot' else info['names']
    rows=[]
    for i,n in enumerate(names):
        x,_,src=read(out,data,n,info)
        path=artifact(out,'fm',n)
        fm=fetch(path,src)
        meta=read_json(path.with_suffix('.json'))
        rows.extend(dict(case=i,**r) for r in meta['rows'])
        arms={}
        for k in BACK:
            r=fetch(artifact(out,k,n),digest([src,sha256(path),k]))
            if not np.array_equal(r['masks'],fm[k]):
                raise ValueError("unpaired replay")
            arms[k]=r
        metrics=dict(backend_metrics(x,arms))
        for k,v in metrics.items():
            rows.append(dict(case=i,seed='online',arm='casl/'+k,**v,
                             **{'d_'+s:v[s]-metrics[BACK[0]][s] for s in ('psnr','ssim','mae','late_psnr')}))
    stats=aggregate(rows)
    if len(stats)!=29 or any(next(iter(g.values()))['n']!=len(names) for g in stats.values()):
        raise ValueError("missing arm")
    if phase=='pilot':
        atomic_json(out/'pilot.json',dict(n=len(names),rows=len(rows)))
        print("MEMORY_PILOT_OK",len(rows),flush=True)
        return
    atomic_json(out/'summary.json',stats)
    table(out/'cases.csv',rows)
    report_bundle(out,['model_run.json','revision.txt','pilot.json','cases.csv','summary.json']+
                  [f'{k}_{p}.json' for k in ('torch','cold','back') for p in ('pilot','rest') if (out/f'{k}_{p}.json').exists()])
    atomic_json(out/'complete.json',dict(cases=len(names),rows=len(rows),**read_json(out/'analysis_receipt.json')))
    print('MEMORY_OK',len(names),len(rows),flush=True)


if __name__=='__main__':
    from .cross_casl import main
    out,data,phase,stage,weights=sys.argv[1:]
    main(Path(out),Path(data),Path(weights),phase,stage,contract=setup,routes=BACK)
    if stage=='back':
        report(Path(out),Path(data),phase)
