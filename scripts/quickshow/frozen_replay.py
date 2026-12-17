"""Evaluation adapter for archived validation actions. Does not train or alter any model.

Only in an allocated environment with the original project importable.
The CLI verifies existing outputs instead of running JAX.
A future solver may pass a zero-argument engine factory to run(). An engine
needs adapter.restore(cold), adapter.state.seed (before each update), and
step(y, mask, force=True, collect_action=True) returning the official tuple.
The engine sees the cold checkpoint, then only one sparse measurement at a time.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,re,time
from pathlib import Path
import numpy as np
from benchmark import baseline,compare,mask_hash,METRICS,PROTOCOLS,digest,HERE


def canonical(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,allow_nan=False).encode('utf-8')).hexdigest()


def write(path,raw):
    p=Path(path)
    t=p.with_suffix(p.suffix+".tmp")
    with t.open('w',encoding='utf-8',newline='') as fp:
        fp.write(raw)
    os.replace(t,p)


def push(path,info):
    write(path,json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def receipt(path,expected):
    if not path.exists():
        return None
    record=json.loads(path.read_text(encoding='utf8'))
    data=record['data']
    if record['sha']!=canonical(data) or data['key']!=expected:
        raise ValueError('changed or stale case receipt')
    return data['row']


def frame_inputs(x,masks,t):
    # No view into a truth or future-frame array is passed out.
    m=np.asarray(masks[t]).copy()
    if m.dtype!=bool or m.shape!=(112,) or m.sum()!=14:
        raise ValueError('incorrect angulation')
    y=np.asarray(x[t])
    if y.shape!=(112,112,1) or y.dtype!=np.float32 or not np.isfinite(y).all():
        raise ValueError('frame format')
    return np.where(m[None,:,None],y,np.float32(0)),m


def frozen_forward(engine,x,masks,cold,keys):
    if not np.array_equal(cold['mask'],masks[0]) or not np.array_equal(
              cold['measurement'],frame_inputs(x,masks,0)[0]):
        raise ValueError('cold observation mismatch')
    if not (len(masks)==len(x)==len(keys)+1):
        raise ValueError('truncated samples')
    # Avoid sharing a mutable buffer with the cached anchor.
    initial=np.asarray(cold['prediction']).copy()
    engine.adapter.restore({k:np.array(v,copy=True) for k,v in cold.items()})
    imgs=[initial]
    seconds=[]
    for t in range(1,len(masks)):
        sparse,m=frame_inputs(x,masks,t)
        if not np.array_equal(np.asarray(engine.adapter.state.seed),keys[t-1]):
            raise ValueError('RNG key mismatch')
        start=time.perf_counter()
        pred,_unused,_dt,_total=engine.step(sparse,m,force=True,collect_action=True)
        pred=np.asarray(pred).copy()  # explicit synchronization and no buffer aliasing
        seconds.append(time.perf_counter()-start)
        if (pred.shape!=x[t].shape or pred.dtype!=np.float32 or not np.isfinite(pred).all()
                or not np.array_equal(m,masks[t])
                or not np.array_equal(sparse,frame_inputs(x,masks,t)[0])):
            raise ValueError('output or input contract violation')
        ii=sparse!=0
        if not np.array_equal(pred[ii],sparse[ii]):
            raise ValueError('official nonzero projection mismatch')
        imgs.append(pred)
    return dict(images=np.stack(imgs),masks=masks.copy(),keys=np.array(keys,copy=True),step_s=np.asarray(seconds))


def summarize_case(x,m,cold,anchor,r,measure):
    if not np.array_equal(r['masks'],m) or not np.array_equal(r['keys'],anchor['keys']):
        raise ValueError('mismatched observations or random keys')
    if not np.array_equal(r['images'][0],cold['prediction']):
        raise ValueError('changed first frame')
    if r['images'].shape!=x.shape or not np.isfinite(r['images']).all():
        raise ValueError('invalid predictions')
    times=np.asarray(r['step_s'])
    if times.shape!=(len(m)-1,) or not np.isfinite(times).all() or np.min(times)<0:
        raise ValueError('time samples')
    scores=measure(x,r)
    if scores.shape!=(len(m)-1,4) or not np.isfinite(scores).all():
        raise ValueError('incomplete per-frame score')
    vals=scores.mean(0)
    return dict(frames=len(m),warm_count=len(m)-1,mask_sha=mask_hash(m),
                cold_mask_sha=mask_hash(m[:1]),psnr=vals[0],ssim=vals[1],mae=vals[2],
                unobserved_mae=vals[3],sync_s=float(times.sum()),first_s=float(times[0]),
                steady_s=float(times[1:].sum()))


def run(out,data,*,mode="replay96",factory=None,arm="archived50",steps=50,
        revision=None,weights_sha=None,config=None,backend="casl",folder=HERE):
    from cognitive_ultrasound.fusion_bench import shared_info,SHARED
    from cognitive_ultrasound.fusion_eval import read,reference_result,quality
    from cognitive_ultrasound.preparation.common import digest as study_hash
    t0=time.perf_counter()
    if mode not in ('replay64','replay96','replay160') or type(steps) is not int or steps<=0:
        raise ValueError('fixed action protocol only')
    n=PROTOCOLS[mode][0]
    out=Path(out).resolve()
    data=Path(data).resolve()
    meta,lens,masks,_,target=baseline(folder)
    # Accept both OUTPUT_ROOT/run and OUTPUT_ROOT/job/replay.
    sibling=out if (out.parent/SHARED).is_dir() else out.parent
    root,info=shared_info(sibling,data)
    if (study_hash(info)!=meta['study'] or study_hash(info['names'])!=meta['cohort']
       or study_hash(info['names'][:n])!=meta['cohort'+str(n) if n<160 else 'cohort']
       or info['score']!=meta['head'] or info['f0']!=meta['fm']):
        raise ValueError('wrong validation study')
    if factory is None:
        if steps!=50 or backend!='casl' or arm!='archived50':
            raise ValueError('archive-only run is 50-step CASL')
        revision=info["revision"]
        weights_sha=canonical(info['official'])
        config=dict(archive=meta['reference'])
    if (not isinstance(config,dict) or not config or
        any(not re.fullmatch('[0-9a-f]{'+str(nchars)+'}',h or '')
              for h,nchars in [(revision,40),(weights_sha,64)]) or
        any(not re.fullmatch('[a-zA-Z0-9_-]+',a) for a in (arm,backend))):
        raise ValueError('incomplete method identity')
    ident=dict(arm=arm,study=meta['study'],gpu=meta['gpu'],lines=14,cold=500,
               particles=2,precision='FP32',readout='immediate',steps=steps,backend=backend,
               revision=revision,config_sha=canonical(config),weights_sha=weights_sha)
    contract=dict(candidate=ident,script=digest(__file__),protocol=mode,config=config,
                  bundle=meta['sha256'],baseline_only=factory is None)
    lock=out/'run.json'
    if lock.exists():
        if canonical(json.loads(lock.read_text(encoding='utf8')))!=canonical(contract):
            raise ValueError('different run already uses this output folder')
    elif out.exists() and any(out.iterdir()):
        raise ValueError('expected empty output or an exact prior run')
    else:
        out.mkdir(parents=True,exist_ok=True)
        push(lock,contract)
    cache=out/'receipts'
    cache.mkdir(exist_ok=True)
    rows=[]
    engine=None
    compute=0
    for i,name in enumerate(info['names'][:n]):
        m=masks[i,:int(lens[i])]
        x,cold,src=read(root,data,name,info)
        if len(x)!=len(m) or not np.array_equal(m[0],cold['mask']):
            raise ValueError('physical frames differ')
        case_file=cache/f'{i:03d}.json'
        key=canonical([contract,i,src,mask_hash(m)])
        row=receipt(case_file,key)
        if row is None:
            anchor=reference_result(root,name,src,'score')
            if anchor is None or not np.array_equal(anchor['masks'],m):
                raise ValueError('reference actions unavailable')
            if factory is not None and engine is None:
                engine=factory()
                if (engine.jax.devices()[0].device_kind!=meta['gpu']
                    or str(engine.jax.config.jax_default_matmul_precision)!='highest'):
                    raise ValueError('wrong device or precision for paired runs')
            a=time.perf_counter()
            r=anchor if factory is None else frozen_forward(engine,x,m,cold,anchor['keys'])
            wall=time.perf_counter()-a
            row=dict(case=i,**ident,**summarize_case(x,m,cold,anchor,r,quality),
                     replay_wall_s=None if factory is None else wall)
            if factory is None and max(abs(v-row[k]) for k,v in zip(METRICS,target[i]))>1.e-7:
                raise ValueError('failed to reproduce recorded reference')
            entry=dict(key=key,row=row)
            push(case_file,dict(data=entry,sha=canonical(entry)))
            compute+=1
        rows.append(row)
        if i%8==7:
            print('VERIFIED',i+1,'/',n,flush=True)
    result=compare(rows,arm,mode,folder)
    result.update(new_rows=compute,archive_only=factory is None,wall_here_s=time.perf_counter()-t0,
                  recorded_sync_total_s=sum(q['sync_s'] for q in rows),
                  steady_ms=1000*sum(q['steady_s'] for q in rows)/sum(q['warm_count']-1 for q in rows),
                  note_time='Archived reference times do not measure a new run. New wall/step timings '
                  'include Python dispatch and host copy. First warm includes JIT on fresh runs.')
    import io
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(out/'metrics.csv',stream.getvalue())
    push(out/'summary.json',result)
    return result


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('out',type=Path)
    args.add_argument('data',type=Path)
    args.add_argument('--mode',choices=['replay64','replay96','replay160'],default='replay96')
    args.add_argument('--folder',type=Path,default=HERE)
    opt=args.parse_args()
    print(json.dumps(run(opt.out,opt.data,mode=opt.mode,folder=opt.folder),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
