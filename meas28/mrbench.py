"""OCMR. Calibrate a single frozen SENSE reader on neutral masks, then replay.
Historical active/random masks are read verbatim; no retraining of any reader.
"""
from pathlib import Path
import hashlib, os, json, sys, time
import numpy as np
import torch
from meas27.adapter import Transfer,selected,acs
from meas27.training import grouped,measures,partition,batch_data
from cognitive_ultrasound.field_mechanism import write_json,write_rows
from .sense import GRID,NITER,solve,solve_series
from . import sense

def read(p):return json.loads(p.read_text('utf-8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def setup():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    return torch.device('cuda:0')

def inventory(src):
    parts=partition(read(src/'index.json'),None)
    stats=[(len({r['group'] for r in seq}),len(seq),sum(r['frames'] for r in seq)) for seq in parts.values()]
    if stats!=[(110,183,4193),(28,49,976),(27,47,1021)]: raise ValueError(stats)
    return parts

def cold(w,budget,mr=True):
    v=torch.rand(1,w,generator=torch.Generator().manual_seed(811+w))
    if mr:v[:,acs(w//2)]=2.
    return torch.zeros_like(v,dtype=torch.bool).scatter(1,v.topk(budget).indices,True)[0]

def controls(w,n,seed,vd,device):
    k=(w+3)//4
    u=torch.rand(n,w,generator=torch.Generator().manual_seed(seed)).clamp_(1e-7,1-1e-7)
    score=-(-u.log()).log()
    if vd:
        score-=4.*(torch.arange(w)-w//2).abs()/(w/2)
    score[:,acs(w//2)]=float('inf')
    sel=torch.zeros_like(score,dtype=torch.bool).scatter_(1,score.topk(k,1).indices,True)
    sel[0]=cold(w,k)
    return sel.to(device)

def check(m,k):
    if not (m.dtype==torch.bool and (m.sum(1)==k).all() and m[:,acs(m.size(1)//2)].all()
            and torch.equal(m[0].cpu(),cold(m.size(1),k))):
        raise ValueError('mask, ACS or initial action changed')

def packmask(m):
    return np.packbits(m.cpu().numpy(),axis=-1).tobytes().hex()

def unmask(code,r,device):
    n,w=r['frames'],r['width']
    bits=np.unpackbits(np.frombuffer(bytes.fromhex(code),dtype=np.uint8).reshape(n,-1),axis=1)
    if bits[:,w:].any():raise ValueError('nonzero padding')
    sel=torch.tensor(bits[:,:w].copy(),device=device,dtype=torch.bool)
    check(sel,r['lines'])
    return sel

def signature(src):
    return dict(index=digest(src/'index.json'),solver=digest(Path(sense.__file__)),
                iterations=NITER,grid={k:list(v) for k,v in GRID.items()})

def locked(src):
    path=Path(os.environ['M28_ROOT'])/'mri-lock/ok.json'
    spec=read(path)
    if spec['signature']!=signature(src) or spec['method']!=max(spec['validation'],key=spec['validation'].get):
        raise ValueError('unlocked solver')
    return spec['method'],digest(path)

@torch.no_grad()
def calibrate(src,parts,out,dev):
    rows=[]
    for i,r in enumerate(parts['val']):
        x,y,_=batch_data(src,[r],dev)
        x,y=x[:,0],y[:,0]
        for vd in (False,True):
            m=controls(r['width'],len(x),1901+i,vd,dev)
            check(m,r['lines'])
            obs=selected(x,m)
            for key in GRID:
                pred=solve_series(obs,m,key)
                result=measures(pred,y)
                rows.append(dict(key=r['key'],group=r['group'],reader=key,arm='vd' if vd else 'random',**result))
        if i%5==0:print('validation',i+1,len(parts['val']),flush=True)
    write_rows(out/'calibration.csv',rows)
    vals={k:grouped([r for r in rows if r['reader']==k],['psnr'])['psnr'] for k in GRID}
    choice=max(vals,key=vals.get)
    info=dict(method=choice,signature=signature(src),validation=vals,revision=os.environ['M27_REV'],
              hardware=torch.cuda.get_device_name(),split='28 validation files, random and variable-density equally weighted')
    print('LOCK',info,flush=True)
    write_json(out/'ok.json',info)

@torch.no_grad()
def rollout(net,x,seed):
    # The policy consumes the previous belief only. Do not invoke its old reader.
    net.configure(x.size(-1)); state=None; seq=[]
    for t,row in enumerate(x):
        eps,idx,_,rnd,_=net.noise(1,seed+t*101,False)
        m,_=net.choose(state,rnd)
        obs=selected(row,m)
        state,_=net.flow(net.signal(obs),m,state,eps,idx)
        seq.append(m[0])
    return torch.stack(seq)

def timed(obs,m,method):
    # No across-time batching in the timed benchmark, even for zero-reference CG.
    stamps=[torch.cuda.Event(enable_timing=True) for _ in range(len(obs)+1)]
    out=[]; p=None
    torch.cuda.synchronize()
    stamps[0].record()
    for i in range(len(obs)):
        p=solve(obs[i:i+1],m[i:i+1],method,p)
        out.append(p)
        stamps[i+1].record()
    torch.cuda.synchronize()
    ms=[a.elapsed_time(b) for a,b in zip(stamps,stamps[1:])]
    return torch.cat(out),dict(recon_cold_ms=ms[0],recon_warm_ms=float(np.mean(ms[1:])),recon_fps=1000*len(ms)/sum(ms))

@torch.no_grad()
def replay(src,parts,out,dev):
    from meas27.adapter import line_signal
    method,lock=locked(src)
    old=src.parent/'mrtrain/mr'
    if digest(old/'best.pt')!=read(old/'locked.json')['sha']:raise ValueError('M27 weight mismatch')
    codes={(v['key'],v['arm']):v['mask'] for v in read(old/'selections.json')}
    assert len(codes)==2*len(parts['test'])
    net=Transfer(True).to(dev)
    net.load_state_dict(torch.load(old/'best.pt',weights_only=True,map_location=dev)['model'])
    net.eval()
    net.signal=lambda obs:line_signal(obs,True)
    rows=[]; masks=[];seen=set(); donor_cache={}
    for i,r in enumerate(parts['test']):
        x,y,_=batch_data(src,[r],dev)
        n,w=r['frames'],r['width']
        actions={arm:unmask(codes[r['key'],arm],r,dev) for arm in ('active','random')}
        # A purely comparative, subject-independent action from training only.
        # Pair by native width, prefer matching view, then longest temporal support.
        pool=[q for q in parts['train'] if q['width']==w]
        donor=min(pool,key=lambda q:(q['view']!=r['view'],q['frames']<n,-q['frames'],q['key']))
        if donor['key'] not in donor_cache:
            train_x,_,_=batch_data(src,[donor],dev)
            donor_cache[donor['key']]=rollout(net,train_x,43125)
        dm=donor_cache[donor['key']]
        idx=torch.arange(n,device=dev).clamp_max(len(dm)-1)
        if n>len(dm):idx[1:]=1+torch.arange(n-1,device=dev)%(len(dm)-1)
        actions['train_replay']=dm[idx]
        for rep in range(3):
            actions['vd'+str(rep)]=controls(w,n,9870+i+rep*1000,True,dev)
        if w not in seen:
            solve_series(x[:2,0],actions['active'][:2],method);seen.add(w)
        for arm,m in actions.items():
            check(m,r['lines'])
            pred,timing=timed(selected(x[:,0],m),m,method)
            scores=measures(pred,y[:,0])
            rows.append(dict(key=r['key'],group=r['group'],arm=arm,frames=n,lines=r['lines'],width=w,
                             donor=donor['key'] if arm=='train_replay' else '',**scores,**timing))
            masks.append(dict(key=r['key'],arm=arm,mask=packmask(m)))
        if i%5==0: print('replay',i+1,len(parts['test']),method,flush=True)
    write_rows(out/'test.csv',rows);write_json(out/'masks.json',masks)
    stats={}
    for arm in ('active','random','vd','train_replay'):
        rr=[r for r in rows if r['arm']==arm or (arm=='vd' and r['arm'].startswith('vd'))]
        stats[arm]=grouped(rr,['psnr','ssim','mae','nrmse','recon_cold_ms','recon_warm_ms'])
    receipt=dict(method=method,lock=lock,hardware=torch.cuda.get_device_name(),revision=os.environ['M27_REV'],
                 results=stats,source_mask_sha=digest(old/'selections.json'),files=27,series=47,frames=1021,
                 timing='reader only, one phase per call')
    write_json(out/'ok.json',receipt)
    print('TEST',receipt,flush=True)

if __name__=='__main__':
    task,dst=sys.argv[1:]
    src=Path(os.environ['M27_ROOT'])/'mrpack'
    func={'mri-lock':calibrate,'mri-replay':replay}[task]
    func(src,inventory(src),Path(dst),setup())
