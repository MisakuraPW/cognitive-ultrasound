"""Paired full-fold adaptation. No test entry point or test metrics."""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .field_data import BATCH, SPAN, buckets, cohort, load, log, save, sha, stream
from .field_link import Link, Linked, Readout, Ranker, ACTION, READ, risk_parts, features, signed_power, naive_power
from .field_mechanism import write_json, write_rows
from .field_model import masked
from .field_release import export, load_model, decision
from .field_steps import sample, mse, db, clone_group, copy_group, assert_close
from .field_train import configure, input_seed

SEED = 1225811
GROUPS = {"means": ("M","MS"), "centers": ("C","CS","CSH"), "rank": ACTION}
AUDIT = ("center","ensemble","var4","shift2","cross")
SCORES = ("now","late","control","frames","interior")


def clone(args):
    return tuple(clone_group(x) for x in args)


class Replay:
    """Warm blocks only. Verify replay against a distinct batch before stepping."""
    def __init__(self, fn, models=()):
        self.fn = fn
        self.params = [p for net in models for p in net.parameters()]
        self.calls = 0
        self.graph = None

    def clear(self):
        for p in self.params:
            p.grad = None

    def __call__(self, *args):
        self.calls += 1
        if self.calls <= 3 or args[0].x.device.type != "cuda":
            self.clear()
            return self.fn(*args)
        if self.calls == 4:
            self.clear()
            self.static = clone(args)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.out = self.fn(*self.static)
            self.grads = [p.grad for p in self.params]
            if any(g is None for g in self.grads):
                raise RuntimeError("unused parameters")
            # Never update weights from the capture itself.
            self.clear()
            return self.fn(*args)
        if self.calls == 5:
            self.clear()
            ref = self.fn(*args)
            grads = [p.grad for p in self.params]
        for dst, src in zip(self.static, args, strict=True):
            copy_group(dst, src)
        self.graph.replay()
        if self.calls == 5:
            for a, b in zip(ref, self.out, strict=True):
                assert_close(a, b)
            assert_close(grads, self.grads)
            log("REPLAY_OK", parameters=len(self.params))
        for p,g in zip(self.params,self.grads,strict=True):
            p.grad = g
        return self.out


def scores(cur, late, sham, q, t, init):
    live = (q.remaining>t).float()
    nxt = (q.remaining>t+1).float()
    now = db(cur.image.detach(), q.x[t+1])
    edge = now if init else now*(1-nxt)
    revisited = edge if late is None else edge+db(late.detach(), q.x[t])
    ctrl = revisited if sham is None else edge+db(sham.detach(), q.x[t])
    return torch.stack((now, revisited, ctrl, live, live if late is not None else live*0),1)*live[:,None]


def readers(engine, heads, fit, q, old, *states):
    cold = old is None
    totals = q.x.new_zeros(len(heads),len(q.remaining),len(SCORES))
    risks = q.x.new_zeros(len(q.remaining),len(AUDIT))
    losses = []
    for t in range(len(q.x)-2):
        init, delay = cold and t==0, not cold or t>=2
        live = (q.remaining>t).float()
        m = engine.policy.cold_mask.expand(len(live),-1) if init else engine.policy.choose(old)[0]
        y = masked(q.x[t+1],m)
        with torch.no_grad():
            b,ctx = engine.flow(y,m,None if init else old.field(),q.noise[t],q.picks[t])
            old = Link(*b,ctx[2])
            if not fit and not init:
                risks += risk_parts(old,q.x[t+1],m)*live[:,None]
        new = []
        for j,(h,s) in enumerate(zip(heads,states,strict=True)):
            with torch.autocast(q.x.device.type,dtype=torch.bfloat16,enabled=fit and q.x.is_cuda):
                cur,late,pred,sham = h(y,m,old,s,delay,True)
            new.append(cur)
            if fit:
                cost = mse(cur.image,q.x[t+1])*engine.spec.correction
                if not init:
                    cost = cost+.1*mse(pred,q.x[t+1])
                if delay:
                    cost = cost+mse(late,q.x[t])*engine.spec.correction
                    if sham is not None:
                        cost = cost+mse(sham,q.x[t])*engine.spec.correction
                losses.append((cost*live).sum())
            else:
                totals[j] += scores(cur,late,sham,q,t,init)
        states = new
    if fit:
        loss = sum(losses)/(len(q.remaining)*(len(q.x)-2))
        loss.backward()
        totals[:, :, 0] = loss.detach()
    return (totals,risks),old,*(s.truncated() for s in states)


@torch.no_grad()
def closed(model, q, old, s):
    cold = old is None
    totals = q.x.new_zeros(1,len(q.remaining),len(SCORES))
    for t in range(len(q.x)-2):
        init = cold and t==0
        m = model.policy.cold_mask.expand(len(q.remaining),-1) if init else model.policy.choose(old)[0]
        old,s,late,*_ = model.receive(masked(q.x[t+1],m),m,old,s,q.noise[t],q.picks[t],not cold or t>=2)
        totals[0] += scores(s,late,None,q,t,init)
    return (totals,),old,s


@torch.no_grad()
def validate(engine, heads, dataset, out, epoch, graph=None):
    names,lengths,d,data = dataset
    arms = list(heads)
    rank = arms[0] in ACTION
    if rank:
        assert len(arms)==1
        model = Linked(engine,policy=heads[arms[0]])
        def fn(*a):
            return closed(model,*a)
    else:
        def fn(*a):
            return readers(engine,list(heads.values()),False,*a)
    graph = graph or Replay(fn)
    plan = buckets(lengths["val"],0,0)
    rows = {a:[] for a in arms}
    for i,x,ls,count in stream(data,"val",names,lengths,plan,0,d):
        states = [None]*(1+len(arms))
        sums = torch.zeros(len(arms),BATCH,len(SCORES),device=d,dtype=torch.float64)
        risk = sums.new_zeros(BATCH,len(AUDIT))
        for t in range(0,len(x)-2,SPAN):
            q = sample(x[t:t+SPAN+2],ls-t,engine.flow.d,input_seed(71827,0,i,t),False)
            stats,*states = (graph if t else fn)(q,*states)
            sums += stats[0]
            if not rank:
                risk += stats[1]
        cases = sums.cpu().numpy()
        audit = risk.cpu().numpy()
        for j,a in enumerate(arms):
            if int(cases[j,:,3].sum())!=count:
                raise ValueError("padding")
            for k,idx in enumerate(plan[i]):
                now,late,ctrl,n,interior = cases[j,k]
                if n!=lengths["val"][idx] or interior!=n-2:
                    raise ValueError("frame alignment")
                row = dict(case=idx,frames=int(n),now=now/n,late=late/n)
                if a=="CS":
                    row.update(control=ctrl/n,evidence=(late-ctrl)/interior)
                if not rank:
                    row.update(zip(AUDIT,audit[k]/(n-1)))
                rows[a].append(row)
    means = {}
    for a,v in rows.items():
        v.sort(key=lambda r:r["case"])
        if [r["case"] for r in v]!=list(range(len(names["val"]))):
            raise ValueError("validation coverage")
        m = {k:float(np.mean([r[k] for r in v])) for k in v[0] if k not in ("case","frames")}
        if not np.isfinite(list(m.values())).all():
            raise ValueError("invalid metrics")
        means[a] = dict(selection=(m["now"]+m["late"])/2,**m)
        write_rows(out/f"{a}-val-{epoch}.csv",v)
    return means,graph

@torch.no_grad()
def observations(net, q, old, state):
    """One uniformly sampled eligible slot per block, weighted by eligible count."""
    from .field_resolve import alternatives, benefits
    offset = 2 if old is None else 0
    batch = len(q.remaining)
    records = []
    for t in range(len(q.x)-2):
        m = net.policy.cold_mask.expand(batch,-1) if old is None else net.policy.choose(old)[0]
        if t>=offset:
            records.append((old,state,m))
        old,state,*_ = net.receive(masked(q.x[t+1],m),m,old,state,q.noise[t],q.picks[t],False)
    count = (q.remaining-offset).clamp(0,len(records))
    slot = (q.tau[0]*count).long().clamp_max(len(records)-1)
    row = torch.arange(batch,device=q.x.device)
    def take(seq):
        return torch.stack(seq)[slot,row]
    def pick(k):
        return type(records[0][k])(*(take(v) for v in zip(*(r[k] for r in records))))
    b,s,m = pick(0),pick(1),take([r[2] for r in records])
    ids,masks = alternatives(m,q.exploration[0])
    t = slot+offset
    # benefits discards one training-only path. Append a dummy to retain all K paths.
    def padded(v):
        a = v[t,row]
        return torch.cat((a,a[:,:1]),1)[None]
    view = q._replace(x=torch.stack((q.x[t,row],q.x[t+1,row])),
                      noise=padded(q.noise),picks=padded(q.picks))
    target = sum(benefits(net,view,0,b,s,masks,ids))*.5
    packed = torch.cat((features(b,"angular"),b.age[:,None]/32),1)
    f = b.forecast[:,:,0]
    raw, corrected = naive_power(f), signed_power(f)
    diag = torch.stack((raw.mean((1,2)),corrected.mean((1,2)),
                        corrected.square().mean((1,2)),(corrected<0).float().mean((1,2))),1)
    return (packed,ids,target,count,net.policy(b).gather(1,ids),diag),old,state


def build_cache(engine,dataset,out,sig):
    names,lengths,d,data = dataset
    cache = out/"cache"
    cache.mkdir(exist_ok=True)
    net = Linked(engine)
    def fn(*a):
        return observations(net,*a)
    replay = Replay(fn)
    paths = {}
    for split in ("train","val"):
        train = split=="train"
        plan = buckets(lengths[split],SEED if train else 0,int(train))
        paths[split] = []
        seen = queries = 0
        sums = torch.zeros(4,dtype=torch.float64)
        for lo in range(0,len(plan),8):
            shard = plan[lo:lo+8]
            path = cache/f"{split}-{lo}.pt"
            paths[split].append(path)
            expected = sum(lengths[split][k]-2 for g in shard for k in g)
            if not path.exists():
                blocks = []
                for j,x,ls,_ in stream(data,split,names,lengths,shard,0,d):
                    old = s = None
                    for t in range(0,len(x)-2,SPAN):
                        q = sample(x[t:t+SPAN+2],ls-t,engine.flow.d,
                                   input_seed(SEED if train else 71827,int(train),lo+j,t),False)
                        stats,old,s = (replay if t else fn)(q,old,s)
                        blocks.append(tuple(z.clone() for z in stats))
                raw = [torch.cat(v) for v in zip(*blocks)]
                keep = raw[3]>0
                save(path,dict(signature=sig,items=[v[keep].cpu() for v in raw]))
                del blocks,raw
            item = load(path)
            if item["signature"]!=sig or item["items"][3].sum().item()!=expected:
                raise ValueError("cache coverage")
            sums += (item["items"][5].double()*item["items"][3][:,None]).sum(0)
            seen += expected
            queries += len(item["items"][3])
            log("CACHE",split=split,group=lo+len(shard),eligible=seen,queries=queries)
        write_json(out/f"cache-{split}.json",dict(eligible=seen,queries=queries,
                   power=dict(zip(("naive","signed","second","negative"),(sums/seen).tolist())),
                   bytes=sum(p.stat().st_size for p in paths[split]),signature=sig))
    return paths


def compute_rank(head,packed):
    n = (2,4,8,9,10,11)[ACTION.index(head.level)]*7
    v = torch.cat((packed[:,:n],torch.zeros_like(packed[:,n:77]),packed[:,77:],
                   head.position.expand(len(packed),-1,-1)),1)
    return head.net(v)[:,0].float()


def rank_pass(heads,paths,d,e,opts=None):
    rng = np.random.default_rng([SEED,e])
    order = rng.permutation(len(paths)) if opts else range(len(paths))
    totals = {a:torch.zeros(5,dtype=torch.float64,device=d) for a in (*heads,"original")}
    steps = 0
    for i in order:
        items = load(paths[i],d)["items"]
        count = len(items[0])
        perm = torch.as_tensor(rng.permutation(count),device=d)
        for ix in perm.split(256):
            x,ids,gain,w,original,_ = (v.index_select(0,ix) for v in items)
            target = gain-gain.mean(1,keepdim=True)
            for a in totals:
                if a=="original":
                    raw = original
                else:
                    raw = compute_rank(heads[a],x).gather(1,ids)
                    if opts:
                        opt = opts[a]
                        opt.zero_grad(set_to_none=True)
                        err = (raw-raw.mean(1,keepdim=True)-20*target).square().mean(1)
                        obj = ((err+.1*raw.mean(1).square())*w).sum()/w.sum()
                        obj.backward()
                        torch.nn.utils.clip_grad_norm_(heads[a].parameters(),1.)
                        opt.step()
                p = raw.detach()-raw.detach().mean(1,keepdim=True)
                diff = (p[:,:,None]-p[:,None,:])*(gain[:,:,None]-gain[:,None,:])
                acc = .5+diff.sign().sum((1,2))/24
                picked = gain.gather(1,p.argmax(1,keepdim=True))[:,0]
                v = torch.stack((acc,picked,gain.max(1).values-picked,
                                 (p-20*target).square().mean(1),torch.ones_like(acc)),1)
                totals[a] += (v*w[:,None]).sum(0)
            steps += 1
    result = {a:dict(zip(("agreement","picked","regret","scaled_mse"),(v[:4]/v[4]).tolist()))
              for a,v in totals.items()}
    return result,steps

def main(out,data,source,group):
    d = configure(SEED)
    release = export(source,out/"release")
    engine = load_model(release,d).requires_grad_(False)
    names,lengths,index = cohort(out,data)
    dataset = names,lengths,d,data
    mode,src,fold = decision(release)
    if fold!=index:
        raise ValueError("split mismatch")
    rank = group=="rank"
    epochs = 6 if rank else 4
    arms = GROUPS[group]
    protocol = dict(seed=SEED,mode=mode,source=src,choice=source.name,index=index,
                    group=group,arms=list(arms),epochs=epochs,span=SPAN,batch=BATCH,
                    revision=(out/"revision.txt").read_text().strip(),
                    frames={k:sum(lengths[k]) for k in ("train","val")},
                    videos={k:len(lengths[k]) for k in ("train","val")})
    file = out/"protocol.json"
    if file.exists() and json.loads(file.read_text())!=protocol:
        raise ValueError("resume mismatch")
    write_json(file,protocol)
    sig = sha(file)
    log("START",protocol=protocol,card=torch.cuda.get_device_name())
    heads,opts = {},{}
    for a in arms:
        torch.manual_seed(SEED)
        heads[a] = Ranker(engine.spec,a).to(d) if rank else Readout(engine.reader,a)
        opts[a] = torch.optim.AdamW(heads[a].parameters(),lr=.001 if rank else .00015,
                                    weight_decay=1.e-4,betas=(.9,.99),fused=True)
    checkpoint = out/"latest.pt"
    e,start,updates,seen,elapsed,curve = 1,0,0,0,0.,[]
    if checkpoint.exists():
        cp = load(checkpoint)
        if cp["signature"]!=sig:
            raise ValueError("checkpoint signature")
        e,start,updates,seen,elapsed,curve = cp["progress"]
        for a in arms:
            heads[a].load_state_dict(cp["net"][a])
            opts[a].load_state_dict(cp["opt"][a])
        log("RESUME",epoch=e,group=start,updates=updates)
    def commit():
        save(checkpoint,dict(signature=sig,progress=(e,start,updates,seen,elapsed,curve),
             net={a:v.state_dict() for a,v in heads.items()},opt={a:v.state_dict() for a,v in opts.items()}))
    def train(*args):
        return readers(engine,list(heads.values()),True,*args)
    clip = {}
    for a, h in heads.items():
        if rank:
            break
        clip[a] = [[p for name,p in h.reader.named_parameters() if not name.startswith("smooth.")],
                   list(h.reader.smooth.parameters())]
        if a=="CS":
            clip[a].append(list(h.sham.parameters()))
    graph = Replay(train,heads.values())
    val_graphs = {}
    reference = time.monotonic()
    if rank:
        paths = build_cache(engine,dataset,out,sig)
        log("CACHE_READY",seconds=time.monotonic()-reference)
    else:
        if not (out/"baseline.json").exists():
            baseline,_ = validate(engine,heads,dataset,out,0)
            write_json(out/"baseline.json",baseline)
            log("FROZEN",metrics=baseline)
    while e<=epochs:
        began = prev = time.monotonic()
        check = elapsed
        for opt in opts.values():
            opt.param_groups[0]["lr"] = (.001 if rank else .00015)*(.6+.4*math.cos(math.pi*(e-1)/epochs))
        if rank:
            if not start:
                res,n = rank_pass(heads,paths["train"],d,e,opts)
                updates += n
                seen = sum(lengths["train"])
                elapsed += time.monotonic()-began
                start = 1
                commit()
                log("FIT_RANK",epoch=e,metrics=res)
            with torch.no_grad():
                metrics,_ = rank_pass(heads,paths["val"],d,0)
            write_json(out/f"rank-{e}.json",metrics)
        else:
            plan = buckets(lengths["train"],SEED,e)
            if seen!=sum(lengths["train"][j] for g in plan[:start] for j in g):
                raise ValueError("incomplete resume")
            initial = seen
            for i,x,ls,n in stream(data,"train",names,lengths,plan,start,d):
                states = [None]*(1+len(arms))
                for t in range(0,len(x)-2,SPAN):
                    q = sample(x[t:t+SPAN+2],ls-t,engine.flow.d,input_seed(SEED,e,i,t),False)
                    if not t:
                        graph.clear()
                    stats,*states = (graph if t else train)(q,*states)
                    for a,h in heads.items():
                        for params in clip[a]:
                            norm = torch.nn.utils.clip_grad_norm_(params,1.,foreach=True)
                            torch._assert_async(torch.isfinite(norm),"nonfinite gradient")
                        opts[a].step()
                    updates += 1
                seen += n
                start = i+1
                loss = float(stats[0][0,0,0])
                now = time.monotonic()
                elapsed = check+now-began
                if start==1 or now-prev>120 or start==len(plan):
                    commit()
                    log("TRAIN",epoch=e,group=start,groups=len(plan),frames=seen,updates=updates,
                        fps=(seen-initial)/(now-began),seconds=elapsed,loss=loss,
                        peak_gb=torch.cuda.max_memory_allocated()/2**30)
                    prev = now
        if seen!=sum(lengths["train"]):
            raise ValueError("training coverage")
        validation = time.monotonic()
        for key in (arms if rank else [group]):
            batch = {key:heads[key]} if rank else heads
            m,val_graphs[key] = validate(engine,batch,dataset,out,e,val_graphs.get(key))
            for a,v in m.items():
                record = dict(epoch=e,arm=a,train_s=elapsed,updates=updates,**v)
                if rank:
                    record.update(metrics[a])
                if v["selection"]>max((r["selection"] for r in curve if r["arm"]==a),default=-math.inf):
                    save(out/f"{a}-best.pt",dict(signature=sig,net=heads[a].state_dict(),record=record))
                curve.append(record)
                log("VALIDATED",**record)
        log("EPOCH",epoch=e,validation_s=time.monotonic()-validation)
        e,start,seen = e+1,0,0
        commit()
    chosen = {}
    for a in arms:
        rows = [r for r in curve if r["arm"]==a]
        write_rows(out/f"{a}-history.csv",rows)
        best = max(rows,key=lambda r:r["selection"])
        file = out/f"{a}-best.pt"
        if load(file)["record"]!=best:
            raise ValueError("best mismatch")
        chosen[a] = dict(sha256=sha(file),**best)
    write_json(out/"complete.json",dict(signature=sig,chosen=chosen,job=os.environ["SLURM_JOB_ID"]))
    log("LINK_OK",chosen=chosen)


if __name__=="__main__":
    with torch.cuda.stream(torch.cuda.Stream(device="cuda:0")):
        main(*map(Path,sys.argv[1:4]),sys.argv[4])
