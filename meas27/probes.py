"""Run independent geometry x depth replicates; pool within video before resampling."""
import csv, json, os, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .events import SPLIT, CENTERS, DEPTHS, summary, write_json, write_rows

def one(args):
    which,out,wide,p,b=args
    start=time.time()
    if which=='e7':from .paired import run_cell
    else:from .coupling import run_cell
    z,names,info=run_cell(out,wide,p,b)
    code='p%d_d%d'%(p,DEPTHS[b])
    write_json(out/(code+'.json'),info)
    np.savez_compressed(out/(code+'.npz'),names=np.array(names),**{s+'_'+k:v for s,rows in z.items() for k,v in rows.items()})
    print(code,'done',round(time.time()-start,1),flush=True)
    return z,names,code,info

def run(task,out):
    t=time.time()
    cfg=json.loads((Path(os.environ['M27_ROOT'])/'echo/ok.json').read_text())
    if cfg['split']!=SPLIT:raise ValueError('wrong split')
    which=task[:2];wide='wide' in task
    if which=='e7':from .paired import PAIRS
    else:from .coupling import PAIRS
    args=[(which,out,wide,p,b) for p in CENTERS for b in range(3)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=list(pool.map(one,args))
    outstats={}; names=data[0][1]; groups=list(data[0][0]['val'])
    cells=[]
    for s in ('val','test'):
        outstats[s]={}
        for group in groups:
            a=np.stack([m[s][group] for m,_,_,_ in data])
            v=a.mean(0)
            if len(v)!=cfg['counts'][s][0] or not np.isfinite(v).all():raise ValueError('missing')
            write_rows(out/(s+'_'+group+'.csv'),[dict(video=i,**dict(zip(names,r))) for i,r in enumerate(v)])
            outstats[s][group]=summary(v,names,None,PAIRS)
            for i,(_,nn,code,info) in enumerate(data):
                assert nn==names
                cells.append(dict(split=s,metric=group,cell=code,**dict(zip(names,a[i].mean(0).tolist()))))
    write_rows(out/'cells.csv',cells)
    full={'task':task,'commit':os.environ.get('M27_REV'),'results':outstats,
          'seconds':time.time()-t,'inputs':cfg,'replicates':len(data),'resamples':3000}
    write_json(out/'ok.json',full)
    print('main',json.dumps(outstats['test'][groups[0]]))
    print('finished',time.time()-t)

if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]))
