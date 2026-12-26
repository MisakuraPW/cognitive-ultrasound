"""Reconcile split lists, checkpoints, complete per-frame budgets and transfer figure inputs.

No training and no model selection in this step. Display data are 8-bit or Boolean.
"""
import csv, json, os, sys, hashlib
from pathlib import Path
import numpy as np
from .inputs import write_json
from .transfer_data import acs
from cognitive_ultrasound.field_mechanism import write_rows

def read(p):return json.loads(p.read_text(encoding='utf8'))
def csvrows(f):
    with f.open(encoding='utf8') as s:return list(csv.DictReader(s))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def check(x,msg):
    if not x:raise ValueError(msg)
def verify_record(r,s,meta):
    w,t=int(r['width']),int(r['frames'])
    n=int(r['lines'])
    check((w,t,n)==(meta['width'],meta['frames'],meta['lines']),'shape')
    bits=bytes.fromhex(s['mask'])
    check(len(bits)==t*((w+7)//8),'wrong bit length')
    mask=np.unpackbits(np.frombuffer(bits,dtype='u1').reshape(t,-1),axis=-1)
    check(not mask[:,w:].any(),'invalid padding')
    m=mask[:,:w]
    check(np.all(m.sum(1)==n) and abs(float(r['actual'])-n/w)<1e-6,'line count')
    check(abs(float(r['coverage'])-m.any(0).mean())<1e-6,'coverage')
    check(abs(float(r['overlap'])-(m[1:]&m[:-1]).sum(1).mean()/n)<1e-6,'overlap')
    if meta['anchors']:
        check(np.all(m[:,acs(w//2)]),'ACS not acquired')
    return m
def run(root,dst,name):
    mr=name.startswith('mr')
    job=root/name
    outputs=read(job/'ok.json')
    pack=root/('mrpack' if mr else 'rfpack')
    meta={r['key']:r for r in read(pack/'index.json')}
    check(set(outputs)==({'mr'} if mr else set('abcdef')),'missing folds')
    extra=[];record=[];curves=[];states={};all_keys=set();display={}
    for fold,r in sorted(outputs.items()):
        base=job/fold
        check(read(base/'result.json')==r,'stale result')
        proto=read(base/'protocol.json')
        check(proto['source_sha']==sha(pack/'index.json'),'pack index changed')
        split=proto['split']
        flat=sum(split.values(),[])
        check(set(flat)==set(meta) and len(flat)==len(meta),'split counts')
        owner={}
        for part,ls in split.items():
            check(sum(meta[k]['frames'] for k in ls)==r['frames'][part],'length mismatch')
            for key in ls:
                m=meta[key]
                if mr:check(m['split']==part,'volume crossed parts')
                if not mr and part=='test':check(m['group']==fold,'test subject mismatch')
                owner.setdefault(m['group'],part)
                check(owner[m['group']]==part,'group shared by partitions')
        test=split['test']
        check(all_keys.isdisjoint(test),'test set overlap in folds')
        all_keys.update(test)
        curve=csvrows(base/'curve.csv')
        check(len(curve)==proto['epochs'],'missing epoch')
        for i,c in enumerate(curve):
            check(int(c['epoch'])==i+1 and int(c['train_frames'])==r['frames']['train']
                and int(c['validation_frames'])==r['frames']['val'],'partial epoch')
            curves.append(dict(fold=fold,**c))
        choice=max(curve[proto['warm']:],key=lambda a:float(a['validation']))
        check(int(choice['epoch'])==r['locked']['epoch'] and sha(base/'best.pt')==r['locked']['sha'],'test checkpoint mismatch')
        traj=read(base/'selections.json')
        mrk={(v['key'],v['arm']):v for v in traj}
        check(len(traj)==len(mrk)==2*len(test),'wrong masks')
        check(proto['revision']==r['revision'],'deployment')
        states[fold]=dict(seed=proto['seed'],gpu=proto['gpu'],amp=proto['amp'],torch=proto['torch'],
                 inference=proto['infer'],parameters=proto['parameters'],epoch=proto['epochs'],
                 revision=r['revision'],steps=r['steps'],locked=r['locked'],train_s=r['train_s'],
                 val_s=r['val_s'],test_s=r['test_s'],allocation_s=r['allocation_s'],
                 peak_gib=r['peak_gib'],split=split,counts=r['counts'],frames=r['frames'])
        first={}
        for mode in ('active','random'):
            rows=csvrows(base/(mode+'.csv'))
            check([v['key'] for v in rows]==test,'test mismatch')
            for row in rows:
                key=row['key'];z=meta[key]
                c=verify_record(row,mrk[(key,mode)],z)
                if mode=='active':
                    first[key]=c[0]
                    if fold==sorted(outputs)[0] and key==test[0]:
                        ex=np.load(base/'example0.npz',allow_pickle=False)
                        check(str(ex['key'])==key and (ex['mask']==c).all(),'example mismatch')
                        check(int(ex['t'])==len(c)//2,'example position')
                        # Full-resolution display. Identical range across all four panels.
                        display=dict(key=key,t=int(ex['t']),mask=c,images=(255*ex['images'].clip(0,1)).round().astype('u1'))
                        extra.append(dict(key=key,arm='active',view=z['view'],scanner=z['scanner']))
                else:
                    check(np.array_equal(first[key],c[0]),'different initial views')
                    if key==str(display.get('key','')):display['random']=c
                record.append(dict(fold=fold,view=z['view'],scanner=z['scanner'],coils=z['coils'],averages=z['averages'],
                     saturation=z['target_saturation'],**row))
    check(all_keys==({k for k in meta if meta[k]['split']=='test'} if mr else set(meta)),'coverage of holdout')
    check('random' in display and len(extra)==1,'missing trace')
    template=record[0]
    check(all(set(row).issubset(template) for row in record),'metric mismatch')
    write_rows(dst/'cases.csv',record)
    write_rows(dst/'curve.csv',curves)
    np.savez_compressed(dst/'display.npz',**display)
    details=dict(source=name,verified=len(all_keys),group_count=len(set(meta[k]['group'] for k in all_keys)),
            frames=sum(meta[k]['frames'] for k in all_keys),folds=states,display=extra,
            index=sha(pack/'index.json'),revision=os.environ['M27_REV'])
    write_json(dst/'ok.json',details)
    print('verified',name,len(all_keys),details['frames'],details['group_count'])

if __name__=='__main__':
    name='mrtrain' if sys.argv[1]=='mraudit' else 'rftrain-abcdef'
    run(Path(os.environ['M27_ROOT']),Path(sys.argv[2]),name)
