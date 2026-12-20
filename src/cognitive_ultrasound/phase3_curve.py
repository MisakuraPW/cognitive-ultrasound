"""Autonomous frozen CASL speed/quality sweep, paired to the validation-96 cold archive.

The 50/50 arm uses the unmodified upstream sampler. Other counts keep its warm
noise interval fixed. No FM actions, reconstructions or trained weights are used.
"""
import sys
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from .config import CASL_COMMIT, ZEA_COMMIT
from .cross_lock import read, fetch, commit_array
from .delayed_casl import CONFIG
from .hybrid_casl import Official
from .hybrid_contract import sample
from .phase3_readout import metrics, slots
from .predict_report import table
from .preparation.casl import Adapter
from .preparation.common import atomic_json, digest, read_json
from .preparation.sampling import guidance_indices
from .provenance import sha256
from .speedbench import CoarseProfile, fingerprint
from .student_protocol import report_bundle

REF = "flow-student-belief-fusion-ref-1977700"
STUDY = "7a460f8d899c754d775ad37a2928bc0ee1962b4c3d4e446dd2aa69a3bea480cc"
DENSE = (50, 4, 8, 12, 16, 25, 100)
ARMS = tuple((k, k) for k in DENSE) + ((8, 4), (16, 4), (16, 8), (50, 10))
N = 96
WARM = 6031
READS = ("now", "same", "middle", "blend", "triple")
KEYS = ("psnr", "ssim", "mae", "unobserved_mae", "mse")


class CurveEngine(Official):
    def __init__(self, ckpt, steps, guides):
        if (steps, guides) == (50, 50):
            super().__init__(ckpt)
        else:
            variant = CoarseProfile(f"curve_{steps}_{guides}", steps=steps, dps=guides)
            self.adapter = Adapter(dict(CONFIG, checkpoint=str(ckpt)), variant.variant())
            self.jax = self.adapter.jax
            self.jax.config.update("jax_default_matmul_precision", "highest")


def prepare(out, data, ckpt):
    root = out.parent / REF
    info = read_json(root / "model_run.json")
    if digest(info) != STUDY or len(set(info["names"][:N])) != N or info["cap"] != 64:
        raise ValueError("Not the frozen val96 manifest")
    if {p.relative_to(ckpt).as_posix(): sha256(p) for p in ckpt.rglob("*")
            if p.is_file()} != info["official"]:
        raise ValueError("Official CASL weights changed")
    if any(fingerprint(data / "val" / n) != info["files"][n] for n in info["names"][:N]):
        raise ValueError("Validation input changed")
    protocol = dict(
        study=STUDY, revision=(out / "revision.txt").read_text().strip(),
        casl=CASL_COMMIT, zea=ZEA_COMMIT, weights=digest(info["official"]),
        cases=N, cap=64, warm_frames=WARM, split="val", fp32=True, particles=2, lines=14,
        read_particle=0, window=3, cold=500, reuse_cold=REF, start=450, noise_index=449,
        seed=int(info["seed"]), acquisition="autonomous", lag1_weights=[0.25, 0.75],
        schedule=[dict(steps=k, dps=g, indices=guidance_indices(k,g).tolist())
                  for k,g in ARMS], steady="exclude first warm frame per video",
        timing="sync input to mask and projected image; exclude audit reads and scoring")
    path = out / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError("Resume protocol mismatch")
    atomic_json(path, protocol)
    return root, info, digest(protocol)


def measure_reads(windows, x, masks):
    """Rows 1..N-1 for now, 1..N-3 for all matched comparisons."""
    obs = np.where(masks[:, None, :, None], x, np.float32(0))
    now, late, later = slots(windows, obs)
    common = len(x) - 3
    if common < 1:
        raise ValueError("Too few frames")
    target, mask = x[1:-2], masks[1:-2]
    out = {}
    all_now = metrics(now[1:], x[1:], masks[1:])
    out["now"] = all_now.mean(0)
    out["same"] = all_now[:common].mean(0)
    y, z, v = now[1:-2], late[1:-1], later[1:]
    for label, image in (("middle", z), ("blend", (y + 3*z)/4),
                         ("triple", np.stack([y,z,v]).mean(0,dtype=float).astype(np.float32))):
        out[label] = metrics(image, target, mask).mean(0)
    return np.stack([out[r] for r in READS])


def run_case(model, x, cold, *, extra_reads=False):
    # The old cold action is common. All subsequent observations are endogenous.
    model.adapter.restore(cold)
    pick = cold["next_mask"]
    np.testing.assert_array_equal(model.current(), pick)
    masks = [cold["mask"]]
    windows = [cold["resume_posterior_samples"][0]]
    timing, seeds = [], []
    start = clock()
    for frame in x[1:]:
        y = sample(frame, pick)
        masks.append(pick)
        pred, pick, act, total = model.step(y, pick, collect_action=True)
        timing.append((act, total))
        # Extra host reads for audits and late readouts are outside model.step.
        state = model.adapter.state
        proposals = np.asarray(state.posterior_samples)
        if proposals.shape != (2,112,112,3) or proposals.dtype != np.float32 or not np.isfinite(proposals).all():
            raise FloatingPointError("Invalid two-particle posterior")
        win = proposals[0]
        np.testing.assert_array_equal(pred, np.where(y != 0, y, win[..., -1:]))
        if pick.shape != (112,) or pick.dtype != bool or pick.sum() != 14:
            raise ValueError("Invalid next action")
        np.testing.assert_array_equal(model.current(), pick)
        windows.append(win)
        seeds.append(np.asarray(state.seed))
    loop_s = clock() - start
    m = np.stack(masks)
    score_start = clock()
    q = measure_reads(np.stack(windows), x, m)
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite quality")
    more = {}
    if extra_reads:
        obs = np.where(m[:, None, :, None], x, np.float32(0))
        later = slots(np.stack(windows), obs)[2]
        more['late2'] = metrics(later[1:], x[1:-2], m[1:-2]).mean(0)
    return dict(q=q, masks=m, keys=np.stack(seeds), timing=np.array(timing), **more,
                loop_s=loop_s, scoring_s=clock()-score_start)


def row_for(i, k, g, result, cold, length):
    mask, t, q = result["masks"], result["timing"], result["q"]
    if (mask.shape != (length,112) or mask.dtype != bool or not np.all(mask.sum(1)==14)
            or not np.array_equal(mask[:2], np.stack([cold["mask"],cold["next_mask"]]))
            or t.shape != (length-1,2) or not np.isfinite(t).all()
            or not (t>0).all() or (t[:,0]>t[:,1]).any() or q.shape != (len(READS),len(KEYS))
            or not np.isfinite(q).all() or length<4):
        raise ValueError("Broken case or benchmark")
    ms = 1000*t[1:,1]
    row = dict(case=i, steps=k, dps=g, warm=length-1, common=length-3,
               lines=14, cold_archive_s=float(cold["seconds"]), first_ms=1000*t[0,1],
               action_ms=1000*t[1:,0].mean(), ms=ms.mean(),
               p50=np.median(ms), p95=np.percentile(ms,95),
               loop_s=float(result["loop_s"]), metrics_s=float(result["scoring_s"]))
    for name, values in zip(READS, q, strict=True):
        row.update({name+"_"+metric:v for metric,v in zip(KEYS,values,strict=True)})
    return row


def main(out, data, ckpt):
    begin = clock()
    root, info, proto = prepare(out, data, ckpt)
    engines, rows, setup = {}, [], {}
    cycle = len(ARMS)
    for i, name in enumerate(info["names"][:N]):
        x, cold, src = read(root,data,name,info)
        keys = None
        # Cycle ordering across videos to avoid assigning drift to a configuration.
        for k,g in ARMS[i%cycle:] + ARMS[:i%cycle]:
            path = out/"cases"/f"{i:03d}"/f"s{k}_g{g}.npz"
            ident = digest([proto,i,k,g,src])
            r = fetch(path,ident)
            if r is None:
                if (k,g) not in engines:
                    t = clock()
                    model = engines[k,g] = CurveEngine(ckpt,k,g)
                    device = model.jax.devices()[0]
                    if device.platform != "gpu":
                        raise RuntimeError("GPU required")
                    setup[f"{k}_{g}"] = clock()-t
                    actual = dict(gpu=device.device_kind, jax=model.jax.__version__,
                                  precision=str(model.jax.config.jax_default_matmul_precision))
                    env = out/"device.json"
                    if env.exists() and read_json(env)!=actual:
                        raise ValueError("Device changed")
                    atomic_json(env,actual)
                r = run_case(engines[k,g],x,cold)
                commit_array(path,r,source=ident)
            if keys is not None:
                np.testing.assert_array_equal(keys,r["keys"])
            keys = r["keys"]
            row = row_for(i,k,g,r,cold,len(x))
            rows.append(row)
            if i == 0:
                print("CHECK",k,g,round(row["ms"],3),round(row["now_psnr"],3),flush=True)
        print("CURVE",i+1,N,"elapsed",round(clock()-begin,1),flush=True)
        if i+1 in (1,4,16,32,64):
            table(out/"progress.csv",rows)
    summary=[]
    for k,g in ARMS:
        group=[r for r in rows if (r["steps"],r["dps"])==(k,g)]
        if len(group)!=N or sum(r["warm"] for r in group)!=WARM:
            raise ValueError("Incomplete common cohort")
        summary.append(dict(steps=k,dps=g,**{key:np.mean([r[key] for r in group])
                     for key in group[0] if key not in ("case","steps","dps")}))
    table(out/"cases.csv",rows)
    table(out/"summary.csv",summary)
    atomic_json(out/"run.json",dict(elapsed_s=clock()-begin,setup_s=setup,cases=N,rows=len(rows)))
    report_bundle(out,["revision.txt","protocol.json","device.json","run.json","summary.csv","cases.csv"])
    atomic_json(out/"complete.json",dict(rows=len(rows),**read_json(out/"analysis_receipt.json")))
    print("CASL_CURVE_OK",len(rows),flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
