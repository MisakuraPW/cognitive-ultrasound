"""Exact full-fold batching, bounded asynchronous host prefetch, atomic provenance."""
import hashlib
import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .field_mechanism import lock, read, write_json, NAMES

BATCH = 24
SPAN = 8


def cohort(out, data):
    out = Path(out)
    names, ref, sig = lock()
    dst = out/"lengths.json"
    # Filenames are ordered by the pinned git manifest. Do not require the CPU
    # study to have reached the front of its queue before a GPU can start.
    source = None
    for p in [dst, *sorted(out.parent.glob("mechanism-*/lengths.json"))]:
        if p.exists():
            index = json.loads(p.read_text("utf8"))
            if index["split"] == sig:
                source = p
                break
    if source is None:
        index = dict(split=sig,lengths={s:[read(data/s/name,True) for name in names[s]] for s in NAMES})
    lengths = index["lengths"]
    for s in NAMES:
        if (len(lengths[s]) != len(names[s]) or min(lengths[s]) < 4
                or sum(lengths[s]) != ref[s]["frames"]):
            raise ValueError("incomplete index "+s)
    if not dst.exists():
        write_json(dst, index)
    hashed = hashlib.sha256(json.dumps(index,sort_keys=True).encode()).hexdigest()
    return names,lengths,hashed


def buckets(lengths, seed, epoch, batch=BATCH):
    """Shuffle across and within time-length buckets. Never drop tail videos."""
    n=len(lengths)
    rng=np.random.default_rng([seed,epoch])
    perturb=rng.uniform(-6,6,n) if epoch else np.zeros(n)
    order=np.argsort(np.asarray(lengths)+perturb,kind="stable").tolist()
    # Split an otherwise tiny last group across its two neighbours; keep long
    # videos out of the short-video batches. Rotate partial groups each epoch.
    count=(n+batch-1)//batch
    parts=[batch]*count
    if n % batch:
        if count==1:
            parts=[n]
        else:
            pos=int(rng.integers(0,count-1)) if epoch else count-2
            both=batch+n%batch
            parts[pos:pos+2]=[both//2,both-both//2]
    start=0
    groups=[]
    for take in parts:
        ids=order[start:start+take]
        if epoch:
            rng.shuffle(ids)
        groups.append(ids)
        start+=take
    if epoch:
        rng.shuffle(groups)
    if sorted(j for group in groups for j in group)!=list(range(n)):
        raise ValueError("duplicate or omitted example")
    return groups


def host_batch(directory, names, lengths, ids, batch=BATCH, span=SPAN, pin=True):
    ns=[lengths[i] for i in ids]
    total=((max(ns)+span-1)//span)*span
    # Data are time-major. Index 0 and the terminal slot are label guards.
    buf=torch.empty((total+2,batch,112,112),dtype=torch.float32,pin_memory=pin)
    a=buf.numpy()
    a[0].fill(0)
    a[:,len(ids):].fill(0)
    for slot,(i,n) in enumerate(zip(ids,ns,strict=True)):
        x=read(directory/names[i])
        if len(x)!=n:
            raise RuntimeError("video changed after locking")
        a[1:n+1,slot]=x
        a[n+1:,slot]=0
    return buf,torch.tensor(ns+[0]*(batch-len(ids)),dtype=torch.int32,pin_memory=pin),sum(ns)


def stream(data, split, names, lengths, plan, start, device, batch=BATCH, span=SPAN):
    """Bound RAM by three outstanding batches. No unordered batches or CUDA in workers."""
    use_cuda=device.type=="cuda"
    with ThreadPoolExecutor(max_workers=2) as pool:
        queue=deque()
        def fill(i):
            queue.append((i,pool.submit(host_batch,data/split,names[split],lengths[split],
                                        plan[i],batch,span,use_cuda)))
        stop=len(plan)
        for i in range(start,min(start+2,stop)):
            fill(i)
        while queue:
            i,fut=queue.popleft()
            x,ns,valid=fut.result()
            if i+2<stop:
                fill(i+2)
            yield i,x.to(device,non_blocking=use_cuda),ns.to(device,non_blocking=use_cuda),valid


def save(path,obj):
    temp=path.with_suffix(".partial")
    torch.save(obj,temp)
    os.replace(temp,path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()


def load(path,device="cpu"):
    return torch.load(path,map_location=device,weights_only=True)


def log(event,**kwargs):
    print(json.dumps(dict(event=event,**kwargs),allow_nan=False),flush=True)
