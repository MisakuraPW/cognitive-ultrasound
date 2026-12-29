"""Full-split OCMR experiments. Run with python -m mri31.run_cycle TASK OUT.
OUT is a new sibling of pack/ and wide/. No modification of those artifacts.
"""
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from collections import defaultdict

import torch

from .beat import BeatBudget, CyclePolicy, acquire_beats, prefix
from .cycle import CycleReader, acquire, high_band, quality_loss
from .cycle_credit import credit_step, evaluate_trace, local_value
from .run import (INDEX, PROTOCOLS, SEED, Budget, Model, batches, dump,
                  encode_mask, key_seed, macro, metrics, norm, save, sha, table)


# Unchanged Wide acquisition in the first three experiments. The four policy
# arms start from the same Wide and the same locked, conditioned cycle reader.
POLICIES = {'phase-now':(0,'now'), 'phase-full':(0,'cycle'),
            'seg-now':(2,'now'), 'seg-full':(2,'cycle')}
BEAT = 'beat-full'
TASKS = ('clock','cycle','plain',BEAT,*POLICIES)
EPOCHS, MIN_EPOCHS, PATIENCE = 100, 24, 15
SCHEDULES = (0,1,2)


def locked(folder, kind, parent=None):
    ckpt = folder/'best.pt'
    spec = json.loads((folder/'spec.json').read_text())
    lock = json.loads((folder/'lock.json').read_text())
    if (spec.get('task',spec.get('mode'))!=kind or spec['index']!=INDEX
            or (parent is not None and spec['wide_sha']!=parent)
            or lock['sha']!=sha(ckpt)):
        raise ValueError('incompatible or unlocked source '+str(folder))
    return torch.load(ckpt,map_location='cpu',weights_only=True),lock['sha']


def diagnostics(trace, start=0, *, adaptive_first=False):
    m = trace.mask[:,0]
    high = high_band(m.size(-1),m.device)
    counts = (m & high).sum(-1)
    active = slice(0 if adaptive_first else 1,None)
    k = min(4,len(m[active]))
    return dict(first_phase=start,
                high_counts_by_order=counts.tolist(),
                high_counts_by_phase=counts.roll(start,0).tolist(),
                high_by_sweep=[(v[:,0]&high).sum(-1).tolist() for v in trace.peripheral],
                no_high_early=(counts[active][:k]==0).float().mean().item(),
                no_high_late=(counts[-k:]==0).float().mean().item(),
                unique_high=(m[active].any(0)&high).sum().item(),
                mask=encode_mask(trace.mask),increments=[encode_mask(v) for v in trace.peripheral])


def clock_effect(logs):
    """Within a given slice and original phase, does later order predict more
    high-band choices? Exclude every fixed decision before centering."""
    bins = defaultdict(list)
    for row in logs:
        values = row['high_counts_by_order']
        for j,count in enumerate(values[1:],1):
            phase = (row['first_phase']+j)%len(values)
            bins[(row['protocol'],row['R'],row['rounds'],row['group'],row['key'],phase)].append(
                (j/(len(values)-1),count))
    pooled = defaultdict(list)
    for (*context,group,key,phase),values in bins.items():
        x = sum(v[0] for v in values)/len(values)
        y = sum(v[1] for v in values)/len(values)
        pooled[(*context,group,key)].extend((a-x,b-y) for a,b in values)
    result = defaultdict(list)
    for (p,r,s,group,key),values in pooled.items():
        xx = sum(x*x for x,y in values)
        if xx>0:
            result[f'{p}{r}_s{s}'].append(dict(group=group,slope=sum(x*y for x,y in values)/xx))
    return {k:macro(v,'slope') for k,v in result.items()}


@torch.no_grad()
def clock(net,folder,rows,dev,out):
    """Validation only. Rotate the replay origin and recompute calibration
    from the new first phase. Counts are saved on BOTH clocks."""
    logs = []
    for (row,),raw,g in batches(folder,[[x] for x in rows],dev):
        for p,r in PROTOCOLS:
            bud = Budget(raw.shape[-1],r,p)
            for start in sorted(set(j*len(raw)//4 for j in range(4))):
                _,y,_ = norm(raw.roll(-start,0),bud)
                for rounds in SCHEDULES:
                    tr = acquire(net,y,g,bud,key_seed(row['key']),rounds)
                    logs.append(dict(key=row['key'],group=row['group'],rounds=rounds,
                                     **bud.info(),**diagnostics(tr,start)))
        print('clock',len(logs))
    dump(out/'val_clock.json',logs)
    dump(out/'within_phase_slope.json',clock_effect(logs))
    return len(logs)


def epoch_plan(rows,task,ep):
    # Over 18 epochs every training slice gets each rate on each clock once.
    # The four credit arms use the same per-slice rate and intervention phase.
    out = []
    for i,row in enumerate(rows):
        if task==BEAT:
            bud = BeatBudget(row['width'],(8,4)[(ep-1+i)%2])
            out.append((row,bud,bud.beats))
            continue
        p,r = PROTOCOLS[(ep-1+i)%len(PROTOCOLS)]
        rounds = POLICIES[task][0] if task in POLICIES else SCHEDULES[((ep-1)//6+i)%3]
        out.append((row,Budget(row['width'],r,p),rounds))
    random.Random(SEED+ep).shuffle(out)
    return out


def train_one(net,reader,task,ep,row,raw,meta,budget,rounds):
    seed = key_seed(row['key'])+ep*811
    ctr,y,truth = norm(raw,budget)
    if task==BEAT:
        rng = random.Random(seed)
        probe = (rng.randrange(budget.beats-1),rng.randrange(len(raw)))
        loss,cost = credit_step(net,reader,y,truth,meta,budget,seed,rounds,'cycle',probe)
        return loss,(cost[0,1]-cost[0,2]).detach()
    if task in POLICIES:
        rng = random.Random(seed)
        phase = rng.randrange(1,len(raw))
        probe = (rng.randrange(max(rounds,1)),phase)
        loss,cost = credit_step(net,reader,y,truth,meta,budget,seed,rounds,POLICIES[task][1],probe)
        return loss,(cost[0,1]-cost[0,2]).detach()
    m = acquire(net,y,meta,budget,seed,rounds).mask
    _,x,_ = evaluate_trace(net,reader,y,m,ctr,seed,legacy=False,conditions=task!='plain')
    return quality_loss(x,truth).mean(),raw.real.new_zeros(())


@torch.no_grad()
def assess(net,reader,task,folder,rows,dev,testing=False,mask_cache=None):
    beat = task==BEAT
    if mask_cache is not None and (beat or task in POLICIES or testing):
        raise ValueError('only frozen acquisition in validation can reuse masks')
    net.eval()
    reader.eval()
    logs = []
    schedules = (POLICIES[task][0],) if task in POLICIES else SCHEDULES
    protocols = [('beat',r) for r in (16,8,4)] if beat else PROTOCOLS
    if beat:
        schedules = (None,)
    stats = defaultdict(list)
    for (row,),raw,meta in batches(folder,[[r] for r in rows],dev):
        seed = key_seed(row['key'])
        if beat:
            full = BeatBudget(raw.shape[-1],4)
            ctr,y,truth = norm(raw,full)
            trajectory = acquire_beats(net,y,meta,full,seed)
        for p,r in protocols:
            if beat:
                bud = BeatBudget(raw.shape[-1],r)
            else:
                bud = Budget(row['width'],r,p)
                ctr,y,truth = norm(raw,bud)
            peak = truth.max().clamp_min(1e-9)
            for rounds in schedules:
                key = (row['key'],p,r,rounds)
                if beat:
                    rounds = bud.beats
                    tr = prefix(trajectory,bud)
                    m = tr.mask
                elif mask_cache is not None and key in mask_cache:
                    m = mask_cache[key].to(dev)
                else:
                    tr = acquire(net,y,meta,bud,seed,rounds)
                    m = tr.mask
                    if mask_cache is not None:
                        mask_cache[key] = m.cpu()
                old,x,fit = evaluate_trace(net,reader,y,m,ctr,seed,legacy=testing,
                                           conditions=task!='plain')
                def score(z):
                    return metrics(z[:,0],truth[:,0],peak)
                values = score(x)
                stats[f'{p}{r}_s{rounds}'].append(dict(group=row['group'],**values))
                if testing:
                    dc = torch.where(m[:,:,None,None],fit-y,0.).abs().max().item()
                    if dc!=0:
                        raise ValueError('inconsistent measurements')
                    record = dict(key=row['key'],group=row['group'],scanner=row['scanner'],view=row['view'],
                                  rounds=rounds,frames=len(y),repeats=row['averages'],
                                  readouts=len(y)*bud.k*row['averages'],**bud.info(),**diagnostics(tr,adaptive_first=beat),
                                  immediate=score(old[0]),lag1=score(old[1]),full=values,dc=dc)
                    if task=='cycle' and r==8:
                        # Avoid changing other phases when estimating the marginal
                        # value to each decoder. No such labels feed validation.
                        record['low_minus_high'] = [
                            dict(phase=i,now_and_full=local_value(net,reader,y,truth,m,ctr,seed,i))
                            for i in (1,len(y)//2,len(y)-1)]
                    logs.append(record)
    summary = {key:{m:macro(v,m) for m in ('psnr','ssim','mae','nmse','temporal_mae')}
               for key,v in stats.items()}
    if testing and len(logs)!=len(rows)*len(protocols)*len(schedules):
        raise ValueError('incomplete test')
    return summary,logs


def run(task,out):
    if task not in TASKS or (out/'ok.json').exists():
        raise ValueError('unknown task or completed output')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 GPU required')
    dev = torch.device('cuda')
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = out.parent
    if out.name!=task or out.is_symlink():
        raise ValueError('use a new, task-specific sibling of pack/')
    split = table(base)
    folder = base/'pack'
    parent,digest = locked(base/'wide','wide')
    net = Model('wide').to(dev,memory_format=torch.channels_last)
    net.load_state_dict(parent)
    net.requires_grad_(False).eval()
    spec = dict(task=task,revision=os.environ.get('M31_REV','local'),wide_sha=digest,
                index=INDEX,seed=SEED,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                acquisition='retrospective phase-binned simulation',
                rounds=(POLICIES[task][0],) if task in POLICIES else SCHEDULES,
                splits={k:[len({x['group'] for x in v}),len(v),sum(x['frames'] for x in v)]
                        for k,v in split.items()})
    out.mkdir(exist_ok=True)
    if task=='clock':
        n = clock(net,folder,split['val'],dev,out)
        dump(out/'ok.json',dict(**spec,records=n))
        return
    reader = CycleReader().to(dev)
    policy = task in POLICIES or task==BEAT
    if policy:
        frozen,spec['reader_sha'] = locked(base/'cycle','cycle',digest)
        reader.load_state_dict(frozen)
        reader.requires_grad_(False).eval()
        if task==BEAT:
            net.policy = CyclePolicy(net.policy).to(dev)
            spec.update(rounds=(1,2,4),budget='ceil(beat*width/16), centered first',
                        feedback='sealed whole-cycle, phase 0 included',train_R=(8,4))
        active = net.policy.requires_grad_(True)
    else:
        active = reader
    spec.update(max_epochs=EPOCHS,minimum_epochs=MIN_EPOCHS,patience=PATIENCE,
                selector=('source-file macro validation PSNR equally over 8x and 4x' if task==BEAT else
                          'validation source-file macro PSNR, equally weighted protocols and schedules'),
                reader=dict(cascades=len(reader.refine),cg=reader.cg,width=24),
                parameters=sum(x.numel() for x in active.parameters()))
    if (out/'spec.json').exists() and json.loads((out/'spec.json').read_text())!=json.loads(json.dumps(spec)):
        raise ValueError('output belongs to another experiment')
    print(spec)
    dump(out/'spec.json',spec)
    lr = 3e-5 if policy else 3e-4
    optim = torch.optim.AdamW(active.parameters(),lr=lr,weight_decay=1e-4)
    history = []
    best,at,skip,updates = -math.inf,0,0,0
    total = [0.,0.]
    if (out/'resume.pt').exists():
        d = torch.load(out/'resume.pt',weights_only=True,map_location='cpu')
        if d['spec']!=spec:
            raise ValueError('resume mismatch')
        active.load_state_dict(d['active'])
        optim.load_state_dict(d['optim'])
        best,at,skip,updates,history,total = (d[k] for k in ('best','at','skip','updates','history','total'))
    def checkpoint(i,values):
        save(dict(spec=spec,active=active.state_dict(),optim=optim.state_dict(),best=best,at=at,
                  updates=updates,history=history,skip=i,total=values),out/'resume.pt')
    val_cache = None if policy else {}
    for ep in range(len(history)+1,EPOCHS+1):
        if ep>MIN_EPOCHS and ep-1-at>=PATIENCE:
            break
        start = time.perf_counter()
        active.train()
        plan = epoch_plan(split['train'],task,ep)
        sums = torch.tensor(total,device=dev)
        for i,((row,),raw,meta) in enumerate(batches(folder,[[v[0]] for v in plan[skip:]],dev),skip):
            _,budget,rounds = plan[i]
            optim.zero_grad(set_to_none=True)
            loss,delta = train_one(net,reader,task,ep,row,raw,meta,budget,rounds)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(active.parameters(),1.,error_if_nonfinite=True)
            updates += 1
            decay = .1+.9*.5*(1+math.cos(math.pi*updates/(EPOCHS*len(plan))))
            optim.param_groups[0]['lr'] = lr*min(updates/75,1.)*decay
            optim.step()
            sums += torch.stack([loss.detach(),delta])
            if (i+1)%32==0 and i+1<len(plan):
                checkpoint(i+1,sums.tolist())
                print('epoch',ep,i+1,len(plan),'updates',updates,'peak',torch.cuda.max_memory_allocated())
        total,skip = [0.,0.],0
        train_s = time.perf_counter()-start
        val,_ = assess(net,reader,task,folder,split['val'],dev,mask_cache=val_cache)
        eligible = [v['psnr'] for k,v in val.items() if task!=BEAT or k!='beat16_s1']
        score = sum(eligible)/len(eligible)
        if not math.isfinite(score):
            raise ValueError('invalid validation')
        if score>best:
            best,at = score,ep
            save(active.state_dict(),out/'best.pt')
        print('epoch',ep,'val',score,'best',at)
        history.append(dict(epoch=ep,updates=updates,train_s=train_s,val_s=time.perf_counter()-start-train_s,
                            train_terms=(sums/len(plan)).tolist(),score=score,val=val))
        dump(out/'history.json',history)
        checkpoint(0,total)
    best_sha = sha(out/'best.pt')
    active.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location=dev))
    dump(out/'lock.json',dict(sha=best_sha,epoch=at,val=best))
    test,records = assess(net,reader,task,folder,split['test'],dev,testing=True)
    if best_sha!=sha(out/'best.pt'):
        raise RuntimeError('weights changed during test')
    dump(out/'test.json',records)
    dump(out/'ok.json',dict(**spec,weights=best_sha,epoch=at,updates=updates,val=best,
                            test=test,records=len(records),peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
