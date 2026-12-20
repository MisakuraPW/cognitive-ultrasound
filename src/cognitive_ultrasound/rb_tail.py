"""Continue the existing score trajectories, never re-run the first 24 updates."""
import sys
from pathlib import Path
import numpy as np
from .recon_bank import bank,item,bind,read_json,atomic_json,digest,sha256,WEIGHT,SHA,commit_array,fetch
from .rb_confirm import CACHE
from .fusion_eval import SCORE,locked
from .hybrid_contract import truth
from .speedbench import fingerprint


def extend(net,head,x,first,n,device):
    import torch
    from .hset_train import generator,process_noise,packed,reveal
    # Counter alignment: original initialization consumed [1,2,56,112], then
    # one [1,4,56,112] draw per warm frame. No network call for existing frames.
    z=torch.as_tensor(first["z"][-1:],device=device)
    rng=generator(device,n,"online")
    torch.randn(1,2,56,112,device=device,generator=rng)
    for _ in range(len(first["z"])-1):
        process_noise(net,packed(net,z),rng)
    values=[]
    masks=[]
    for frame in x[len(first["z"]):]:
        m=head.plan(net,z)[0]
        y=reveal(torch.as_tensor(frame[None],device=device),m)
        eps=process_noise(net,packed(net,z),rng)
        z=head.assimilate(net,z,y,m,eps,None)
        values.append(z[0])
        masks.append(m[0])
    if not values:return dict(z=first["z"][:0],mask=first["mask"][:0],label=x[:0])
    return dict(z=torch.stack(values).cpu().numpy(),mask=torch.stack(masks).cpu().numpy(),
                label=x[len(first["z"]):])


def main(out,data):
    import torch
    from .predict_run import configure,environment,load,StudentFlow
    from .hset_train import Strategy
    root,meta,index,seal=bank(out,CACHE)
    _,base,c,_=locked(out,data)
    score=out.parent/SCORE/"selected.pt"
    if sha256(score)!=SHA or sha256(base/"selected.pt")!=WEIGHT or c["groups"]["train"]!=meta["groups"]["train"]:
        raise ValueError("identity")
    lock=dict(revision=(out/"revision.txt").read_text().strip(),seal=seal,cap=64,
              rng="online",prefix=24,cohort=digest(c["groups"]["train"]))
    bind(out,lock)
    device=configure(False,3)
    atomic_json(out/"device.json",environment(device))
    net=StudentFlow("a-large",stable=True)
    net.load_state_dict(load(base/"selected.pt")["model"])
    head=Strategy("score")
    head.load_state_dict(load(score))
    for model in [net,head]:model.to(device).eval().requires_grad_(False)
    records=[]
    with torch.no_grad():
        for i,n in enumerate(c["groups"]["train"]):
            p=out/"tail"/f"{i:04}.npz"
            key=digest([lock,index["train"][i]])
            a=fetch(p,key)
            if a is None:
                if fingerprint(data/"train"/n)!=c["files"][n]["file"]:raise ValueError("data")
                x=truth(data,"train",n,64)[...,0]
                first=item(root,index,"train",i)
                np.testing.assert_array_equal(first["label"],x[:24])
                a=extend(net,head,x,first,n,device)
                if i<2:
                    check=extend(net,head,x,{k:v[:1] for k,v in first.items() if k in ("z","mask")},n,device)
                    for k in ("mask","z"):
                        np.testing.assert_array_equal(check[k],np.concatenate([first[k][1:],a[k]]))
                    print("PREFIX_VERIFIED",i,flush=True)
                if not np.isfinite(a["z"]).all() or not (a["mask"].sum(1)==14).all():raise ValueError("tail")
                commit_array(p,a,source=key)
            records.append(dict(sha=sha256(p),length=len(a["z"])))
            if (i+1)%32==0:print("TAIL",i+1,flush=True)
    atomic_json(out/"index.json",records)
    atomic_json(out/"complete.json",dict(lock=digest(lock),index=digest(records)))
    print("TAIL_OK",len(records),sum(r["length"] for r in records),flush=True)


if __name__=="__main__":main(*map(Path,sys.argv[1:3]))
