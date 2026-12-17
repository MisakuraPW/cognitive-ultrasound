"""Post-hoc single route: saved F0 masks, retained mean and 56 deviation modes."""
import hashlib
from pathlib import Path
import sys
import numpy as np
from .calibrate_report import setup, PREVIOUS, compare, summary
from .cross_lock import read, fetch, artifact, commit_array
from .preparation.common import atomic_json, read_json, digest
from .provenance import sha256
from .predict_report import table,interval
from .student_protocol import report_bundle

ARCHIVE='56da0474be9a49340b6ed98c221508d2708ed4d99aeed6edec7a02d3870c6187'
INFO='dceea87028421f1c12a3128b29920ef3a7c09fc1394ebfa7c7659665513be735'
BLOBS={'cross_casl':'8dc04c63b83cbbb738159bad939f8123f2918a6f',
       'hybrid_casl':'b4ba624b1a0c9bc5423b79ecc9b30dd5b9cbe89e',
       'memory_fm':'e31c2228cf469a9732ca5eb7ab62336980aa10b6'}


def unpack(fm,arm):
    key='f0_online_auto_'+arm
    m=np.unpackbits(fm[key],axis=-1).astype(bool)
    prop=np.unpackbits(fm[key+'_proposed'],axis=-1).astype(bool)
    if m.shape!=fm['m112_d112'].shape or not (m.sum(1)==14).all() or not np.array_equal(m[1:],prop):
        raise ValueError('mask or proposal alignment')
    return m


def validate_code():
    for k,expected in BLOBS.items():
        b=Path(__file__).with_name(k+'.py').read_bytes().replace(b'\r\n',b'\n')
        if hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()!=expected:
            raise ValueError('changed replay code '+k)


def main(out,data,checkpoint):
    from .cross_casl import replay
    from .hybrid_casl import Official
    validate_code()
    old=out.parent/PREVIOUS
    if sha256(old/'analysis.tar.gz')!=ARCHIVE or sha256(old/'model_run.json')!=INFO:
        raise ValueError('B archive')
    _,_,_,info,_=setup(out,data)
    if {f.relative_to(checkpoint).as_posix():sha256(f) for f in checkpoint.rglob('*') if f.is_file()}!=info['official']:
        raise ValueError('weights')
    engine=Official(checkpoint)
    rows=[]
    for i,n in enumerate(info['names']):
        x,a,src=read(old,data,n,info)
        fmfile=artifact(old,'fm',n)
        fm=fetch(fmfile,src)
        p=artifact(old,'m112_d112',n)
        ref=fetch(p,digest([src,sha256(fmfile),'m112_d112']))
        if not np.array_equal(unpack(fm,'m112_d112'),ref['masks']) or not np.array_equal(ref['masks'],fm['m112_d112']):
            raise ValueError('B reference mismatch')
        mask=unpack(fm,'m112_d56')
        if not np.array_equal(mask[:2],ref['masks'][:2]):
            raise ValueError('common start')
        path=artifact(out,'m112_d56',n)
        key=digest([ARCHIVE,src,sha256(fmfile),sha256(p),'m112_d56'])
        r=fetch(path,key)
        if r is None:
            r=replay(engine,x,a,mask)
            if not np.array_equal(r['keys'],ref['keys']):
                raise ValueError('RNG')
            commit_array(path,r,source=key)
        if not np.array_equal(r['masks'],mask) or not np.array_equal(r['images'][0],ref['images'][0]):
            raise ValueError('alignment')
        for row in compare(x,dict(reference=ref,auto=r)):
            rows.append(dict(case=i,**row))
        print('EXTRA_REPLAY',i+1,len(x),flush=True)
    if len(rows)!=64:
        raise ValueError('incomplete')
    stat=summary(rows)
    for k,q in stat['casl/auto'].items():
        v=np.array([r[k] for r in rows if r['arm']=='casl/auto'])
        q.update(p05=float(np.quantile(v,.05)),minimum=float(min(v)),maximum=float(max(v)))
    table(out/'cases.csv',rows)
    atomic_json(out/'summary.json',stat)
    atomic_json(out/'source.json',dict(arm='m112_d56',posthoc=True,archive=ARCHIVE,info=INFO,blobs=BLOBS,
                                      gpu=engine.jax.devices()[0].device_kind,jax=engine.jax.__version__))
    report_bundle(out,['model_run.json','revision.txt','cases.csv','summary.json','source.json'])
    atomic_json(out/'complete.json',dict(cases=32,**read_json(out/'analysis_receipt.json')))
    print('EXTRA_OK',len(rows),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
