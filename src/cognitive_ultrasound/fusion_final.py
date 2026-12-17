"""Single locked prospective route. Never choose by test scores."""
from pathlib import Path
import sys,hashlib
import numpy as np
from .fusion_eval import (policies,locked,official,table,read_json,digest,atomic_json,sha256,
                          fetch,bind,commit_array,report_bundle,WEIGHT,SHA,SCORE)
from .student_protocol import artifact,read_case,archive_arrays,committed,frames_for
from .student_casl import teacher_cold,quality
from .hybrid_contract import official_seed
from .speedbench import measurements
from .hset_report import chosen

PILOT=3
ROUTES={"real1":1977746,"dist1":1977747,"continue1":1977748}
# To enable, commit ONE choice (arm, checkpoint SHA or analytic identity, reference study SHA).
CHOICE=("score","a5b1014b1acc99bab83fab33fb1614713837d04dc773ab632b8d2187b86a42d3","7a460f8d899c754d775ad37a2928bc0ee1962b4c3d4e446dd2aa69a3bea480cc")


def check_choice(arm,weight,study):
    if arm not in (*ROUTES,"score","empirical","template") or len(weight)!=64 or len(study)!=64:
        raise ValueError("one validated winner required")
    if arm=="score" and weight!=SHA:
        raise ValueError("wrong score")


def contract(out,data):
    if CHOICE is None:
        raise ValueError("No winner locked. Test disabled.")
    check_choice(*CHOICE)
    arm,weight,study=CHOICE
    from .fusion_bench import shared_info
    parent,info=shared_info(out,data)
    teacher,base,c,_=locked(out,data)
    names=c["groups"]["test"]
    if digest(info)!=study or len(set(names))!=500 or len(names)!=500 or sum(c["files"][n]["count"] for n in names)!=88167:
        raise ValueError("test identity")
    if arm in ROUTES:
        root=out.parent/f"flow-student-belief-fusion-{arm}-{ROUTES[arm]}"
        rec=read_json(root/"model_run.json")
        if rec["arm"]!=arm or rec["shared"]!=study or chosen(root)["weights"]!=weight:
            raise ValueError("winning checkpoint")
    elif arm in ("template","empirical") and digest([arm,info["kernel"]])!=weight:
        raise ValueError("analytic winner")
    meta=dict(choice=list(CHOICE),revision=(out/"revision.txt").read_text().strip(),
              names=digest(names),f0=WEIGHT,teacher=digest(c),seed=c["seed"],
              precision="FP32",cold=500,warm=50,lines=14,particles=2,student=[4,2],pilot=PILOT)
    bind(out,meta)
    return teacher,base,c,names,info,meta


def sparse(x,m):
    if m.shape!=(len(x),112) or m.dtype!=bool or not (m.sum(1)==14).all():
        raise ValueError("trajectory")
    return np.where(m[:,None,:,None],x,0)


def checked(teacher,base,c,data,n,meta):
    x=frames_for(data,"test",n)
    a=read_case(teacher,c,data,"test",n)
    cold=teacher_cold(a)
    old=read_json(artifact(teacher,"references","test",n,".json"))
    f=artifact(base,"acquired","test-2nfe",n)
    if not committed(f):
        raise ValueError("missing F0")
    hist=read_json(f.with_suffix(".json"))
    fm=archive_arrays(f)
    r=read_json(artifact(base,"replay","test-2nfe",n,".json"))
    source=artifact(teacher,"teacher","test",n)
    if (len(x)!=c["files"][n]["count"] or old["teacher_case_sha"]!=sha256(source)
        or hist["checkpoint"]!=WEIGHT or hist["steps"]!=2 or r["acquired_sha"]!=hist["sha256"]
        or r["warm_steps"]!=50 or r["references"]!=old or
        any(v["case"]!=n or v["frames"]!=len(x) or v["lines"]!=14 for v in (old,r))
        or not np.array_equal(sparse(x,fm["mask"]),fm["measurement"])
        or not np.array_equal(cold["mask"],fm["mask"][0])
        or not np.array_equal(cold["mask"],a["native_mask"][0])
        or not np.array_equal(cold["measurement"],fm["measurement"][0])
        or any(int(v["seed"])!=official_seed(c["seed"],n) for v in (cold,fm))
        or not np.array_equal(cold["valid"],[False,False,True])):
        raise ValueError("source alignment")
    sparse(x,a["native_mask"])
    return x,a,cold,fm,r,digest([meta,n,hist["sha256"],old["teacher_case_sha"],digest(r)])


def collect(out,data,stage,graph=False):
    from .fusion_online import acquire,OnlinePlanner
    import torch
    from .hset_train import rollout,load,Strategy
    from .fusion_train import Fusion
    teacher,base,c,names,info,meta=contract(out,data)
    model,p,heads=policies(out,base,info)
    arm=CHOICE[0]
    if arm in ROUTES:
        root=out.parent/f"flow-student-belief-fusion-{arm}-{ROUTES[arm]}"
        head=Strategy("score") if arm=="continue1" else Fusion(heads["score"].state_dict(),p,arm=="real1")
        head.load_state_dict(load(root/"selected.pt"))
        heads[arm]=head.to(p.device).eval()
    planner=OnlinePlanner(model,heads[arm],p,graph)
    audit=[]
    for i,n in enumerate(names):
        if (i<PILOT)!=(stage=="pilot"):
            continue
        x,a,cold,fm,r,src=checked(teacher,base,c,data,n,meta)
        path=artifact(out,"action","test",n)
        if stage!="pilot" and fetch(path,src) is not None:
            continue
        frames=torch.as_tensor(x[...,0],device=p.device)
        init=[torch.as_tensor(q[None],device=p.device) for q in
              (cold["resume_posterior_samples"][...,-1],cold["mask"],cold["measurement"][...,0])]
        if i<PILOT:
            _,m,_=rollout(model,heads["f0"],frames,init,n,p)
            if not np.array_equal(m.cpu().numpy(),fm["mask"]):
                raise ValueError("pilot did not reproduce F0 decisions")
        m,dt,row,states=acquire(planner,frames,init,n,audit=stage=="pilot")
        if stage=="pilot":
            z,acts,old=rollout(model,heads[arm],frames,init,n,p)
            if not np.array_equal(m,acts.cpu().numpy()) or not torch.equal(z[:-1],torch.cat(states[1:])):
                raise ValueError("online state or action changed")
            audit.append(dict(case=i,prior_ms=old["action_ms"],**row))
        commit_array(path,dict(bits=np.packbits(m,axis=1),ms=np.asarray(dt)),source=src,
                     observed=hashlib.sha256(sparse(x,m).tobytes()).hexdigest(),stats=row)
        print("LOCKED_ACT",i+1,flush=True)
    if stage=="pilot":
        atomic_json(out/"mode.json",dict(run=digest(meta),graph=graph,audit=audit))


def historical(row,mask,f0,native):
    """Times are in seconds and use each historical run's own warm trimming."""
    extra=dict(cold_s=float(row["cold_s"]),f0_replay_s=float(row["replay_s"]),
               f0_stream_s=float(row["stream_s"]))
    for tag,ref,other in (("f0",row,f0),("native",row["references"]["native"],native)):
        if other.shape!=mask.shape or not np.array_equal(mask[0],other[0]):
            raise ValueError("misaligned historical mask")
        extra[tag+"_warm_action_s"]=float(np.mean(ref["warm_action_s"]))
        extra[tag+"_overlap"]=float((mask[1:]&other[1:]).sum(1).mean())
    if not np.isfinite(list(extra.values())).all():
        raise ValueError("invalid historical summary")
    return extra


def run(out,data,checkpoint,stage):
    from .hybrid_casl import replay
    teacher,base,c,names,info,meta=contract(out,data)
    e=official(checkpoint,info)
    if "A6000" not in e.jax.devices()[0].device_kind:
        raise ValueError("paired hardware required")
    rows=[]
    compact=[]
    align=[]
    for i,n in enumerate(names[:PILOT] if stage=="pilot" else names):
        x,a,cold,fm,r,src=checked(teacher,base,c,data,n,meta)
        path=artifact(out,"action","test",n)
        plan=fetch(path,src)
        act=read_json(path.with_suffix(".json"))
        mask=np.unpackbits(plan["bits"],axis=1).astype(bool)
        y=sparse(x,mask)
        if hashlib.sha256(y.tobytes()).hexdigest()!=act["observed"]:
            raise ValueError("measurement checksum")
        dest=artifact(out,"compact","test",n)
        key=digest([src,sha256(path)])
        z=fetch(dest,key)
        if z is None:
            if i<PILOT:
                yy,_,_=replay(e,cold,fm["mask"],fm["measurement"])
                old=quality(x,yy,fm["mask"])
                for section in old:
                    for k,v in old[section].items():
                        if abs(v-r["quality"][section][k])>2e-4:
                            raise ValueError("pilot did not reproduce F0 quality")
                first=quality(x[1:64],yy[1:64],fm["mask"][1:64])["all"]["psnr"]
            pred,dt,total=replay(e,cold,mask,y)
            qa=quality(x,pred,mask)
            frame=np.array([[v[k] for k in ("psnr","ssim","mae","unobserved_mae")]
                for t in range(len(x)) for v in [measurements(x[t],pred[t],np.broadcast_to(mask[t,None,:,None],x[t].shape))]])
            z=dict(frame=frame,dt=dt)
            if i<PILOT:
                z["f0_prefix"]=np.asarray(first)
            commit_array(dest,z,source=key,quality=qa,replay_s=total,cold_pointer=str(artifact(teacher,"teacher","test",n)))
        receipt=read_json(dest.with_suffix(".json"))
        row=dict(case=i,frames=len(x),first_psnr=float(z["frame"][0,0]),
                 first64_warm_psnr=float(z["frame"][1:64,0].mean()),replay_s=receipt["replay_s"],**act["stats"])
        row.update(historical(r,mask,fm["mask"],a["native_mask"]))
        if i<PILOT:
            align.append(dict(case=i,frames=len(x),warm_count=min(len(x),64)-1,
                              first64_warm_psnr=float(z["f0_prefix"])))
        for tag,d in (("winner",receipt["quality"]),("f0",r["quality"]),("native",r["references"]["native"]["quality"])):
            for seg,metrics in d.items():
                row.update({f"{tag}_{seg}_{k}":v for k,v in metrics.items()})
        rows.append(row)
        compact.append((plan["bits"],plan["ms"],z["frame"],z["dt"]))
        print("LOCKED_BACK",i+1,flush=True)
    if len(align)!=PILOT or not all(np.isfinite(a["first64_warm_psnr"]) for a in align):
        raise ValueError("pilot alignment")
    atomic_json(out/"pilot_alignment.json",dict(f0=WEIGHT,run=digest(meta),cases=align))
    if stage=="rest":
        np.savez_compressed(out/"frames.npz",**{k:np.concatenate(values) for k,values in
          zip(("mask","decision_ms","metrics","replay_s"),zip(*compact))})
        table(out/"cases.csv",rows)
        atomic_json(out/"backend.json",dict(frames=sha256(out/"frames.npz"),gpu=e.jax.devices()[0].device_kind))
        report_bundle(out,["pilot_alignment.json","mode.json","model_run.json","backend.json","torch.json","revision.txt","cases.csv"])
        atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
        print("LOCKED_OK",len(rows))


if __name__=="__main__":
    out,data,checkpoint=map(Path,sys.argv[1:4])
    fn,stage=sys.argv[4:]
    if fn in ("act","graph"):
        if fn=="graph" and stage=="rest":
            mode=read_json(out/"mode.json")
            if not mode["graph"] or mode["run"]!=digest(contract(out,data)[-1]):
                raise ValueError("graph not certified")
        collect(out,data,stage,graph=fn=="graph")
    else:
        run(out,data,checkpoint,stage)
