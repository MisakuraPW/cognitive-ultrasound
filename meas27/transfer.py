"""One complete training, validation and frozen test per independent raw split."""
from pathlib import Path
import sys,os,json,time,hashlib,platform
import numpy as np
import torch
from .inputs import write_json
from cognitive_ultrasound.field_mechanism import write_rows
from .training import (partition, batches, batch_data, train_batch, validation,
                       evaluate, grouped, SPAN,BATCH,SEED)
from .adapter import Transfer

def save(dest,data):
    temp=dest.with_suffix('.saving')
    torch.save(data,temp)
    os.replace(temp,dest)

def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def finish(dst,model,root,rows,device):
    results,masks=evaluate(model,root,rows,device,dst)
    write_json(dst/'selections.json',masks)
    scores={}
    for tag in ('active','random'):
        arms=[r for r in results if r['arm']==tag]
        if len(arms)!=len(rows):raise ValueError('test count mismatch')
        write_rows(dst/(tag+'.csv'),arms)
        keys=[k for k in arms[0] if k not in ('key','source','group','arm','frames','width','lines')]
        scores[tag]=grouped(arms,keys)
    return scores

def mainfold(src,rows,fold,dst,device,*,setup=None):
    start=time.time()
    mr=fold is None
    epochs=24 if mr else 48;warm=3 if mr else 6
    data=partition(rows,fold) if setup is None else setup['data']
    dst.mkdir(exist_ok=True)
    split={s:[r['key'] for r in ls] for s,ls in data.items()}
    frames={s:sum(q['frames'] for q in x) for s,x in data.items()}
    counts={s:len(ls) for s,ls in data.items()}
    torch.manual_seed(SEED)
    model=(Transfer(mr) if setup is None else setup['factory']()).to(device)
    fixed=getattr(model,'fixed_reader',False)
    use_amp=torch.cuda.is_bf16_supported()
    protocol=dict(model='fresh_TD',fold=fold,epochs=epochs,warm=warm,span=SPAN,batch=BATCH,seed=SEED,
        revision=os.environ['M27_REV'],source_sha=digest(src/'index.json'),gpu=torch.cuda.get_device_name(),
        gpu_memory=torch.cuda.get_device_properties(0).total_memory,torch=torch.__version__,cuda=torch.version.cuda,
        python=platform.python_version(),amp='bf16' if use_amp else 'off',infer='fp32',selection='mean valid PSNR (now + lag)/2 after warm',
        frames=frames,counts=counts,split=split,parameters=sum(p.numel() for p in model.parameters()))
    if setup is not None:
        protocol['extension']=setup['details']
        if fixed:protocol['selection']='validation immediate fixed-SENSE PSNR after warm'
        if (dst/'protocol.json').exists():
            old=json.loads((dst/'protocol.json').read_text())
            if old!=protocol:raise ValueError('incompatible training protocol')
    write_json(dst/'protocol.json',protocol)
    print('TRAIN',fold,protocol['gpu'],protocol['amp'],counts,frames,flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.01)
    curve=[]; best=-np.inf;steps=0
    if (dst/'last.pt').exists():
        cp=torch.load(dst/'last.pt',map_location=device,weights_only=True)
        if cp['source']!=protocol['source_sha'] or cp['split']!=split:raise ValueError('resume mismatch')
        model.load_state_dict(cp['model']);opt.load_state_dict(cp['optimizer'])
        curve=cp['curve'];best=cp['best'];steps=cp['steps']
    for e in range(len(curve)+1,epochs+1):
        model.train()
        t=time.time(); total=torch.zeros(7,device=device)
        blocks=batches(data['train'],e)
        for ib,rs in enumerate(blocks):
            x,y,lens=batch_data(src,rs,device)
            vals,steps=train_batch(model,opt,x,y,lens,e,epochs,ib,len(blocks),steps,use_amp,warm)
            total+=vals
            if (ib==0 and e==1) or (ib+1)%25==0:
                print('train',fold,e,ib+1,'/',len(blocks),'frames',int(total[-1]),'steps',steps,flush=True)
            del x,y,lens
        totals=total.detach().cpu().numpy()
        if not np.isfinite(totals).all() or int(totals[-1])!=frames['train']:raise ValueError('training')
        t1=time.time();v=validation(model,src,data['val'],device);t2=time.time()
        objective=float(v['now'] if fixed else (v['now']+v['lag'])/2)
        selected=e>warm and objective>best
        r=dict(epoch=e,steps=steps,train_s=t1-t,val_s=t2-t1,train_frames=frames['train'],
               validation_frames=frames['val'],measurement='random' if e<=warm else 'gain',
               training_loss=float(totals[0]/totals[-1]),flow_loss=float(totals[1]/totals[-1]),
               image_loss=float(totals[2]/totals[-1]),validation=objective,**v)
        if fixed:
            r.pop('lag')
            r.pop('image_loss')
        curve.append(r)
        if selected:
            best=objective
            save(dst/'best.pt',dict(model=model.state_dict(),selection=r))
        write_rows(dst/'curve.csv',curve)
        save(dst/'last.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),steps=steps,best=best,
             source=protocol['source_sha'],split=split,curve=curve))
        print('epoch',fold,e,'updates',steps,'val now/lag',round(v['now'],4),'n/a' if fixed else round(v['lag'],4),
              'selected',selected,'train/val_s',round(t1-t,2),round(t2-t1,2),flush=True)
    first=torch.load(dst/'best.pt',map_location=device,weights_only=True)
    chosen=first['selection']
    if chosen['validation']!=max(r['validation'] for r in curve[warm:]):raise ValueError('choice not locked')
    model.load_state_dict(first['model'])
    lock=dict(epoch=chosen['epoch'],validation=chosen['validation'],sha=digest(dst/'best.pt'))
    write_json(dst/'locked.json',lock)
    test_start=time.time()
    result=finish(dst,model,src,data['test'],device)
    if digest(dst/'best.pt')!=lock['sha']:raise ValueError('weight changed')
    stats=dict(arm=fold or 'mr',revision=protocol['revision'],steps=steps,locked=lock,gpu=protocol['gpu'],
               counts=counts,frames=frames,seed=SEED,evaluation=result,
               peak_gib=torch.cuda.max_memory_allocated()/2**30,
               train_s=sum(r['train_s'] for r in curve),val_s=sum(r['val_s'] for r in curve),
               test_s=time.time()-test_start,allocation_s=time.time()-start)
    write_json(dst/'result.json',stats)
    print('TEST',fold,json.dumps(stats),flush=True)
    return stats

def run(task,out):
    if not torch.cuda.is_available():raise ValueError('GPU allocation required')
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda:0')
    mr=task.startswith('mr')
    src=Path(os.environ['M27_ROOT'])/('mrpack' if mr else 'rfpack')
    prep=json.loads((src/'ok.json').read_text())
    rows=json.loads((src/'index.json').read_text())
    if len(rows)!=prep['series'] or sum(r['frames'] for r in rows)!=prep['frames']:raise ValueError('cached manifest')
    folds=[None] if mr else list(task.split('-')[1])
    if not mr and not (folds and set(folds).issubset(set('abcdef')) and len(set(folds))==len(folds)):
        raise ValueError('invalid allocation')
    ans={}
    for f in folds:
        torch.cuda.reset_peak_memory_stats()
        ans[f or 'mr']=mainfold(src,rows,f,out/(f or 'mr'),device)
    write_json(out/'ok.json',ans)

if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]))
