"""One from-scratch experiment. No checkpoints, action traces or targets from a teacher."""
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from .acceleration_cohort import lock_cohort
from .config import ROOT
from .native_belief import (
    Belief, NativeSystem, PhaseValue, all_actions, features, jump,
    low, mask_of, reveal, rng_noise,
)
from .preparation.common import atomic_json, digest, read_frames
from .provenance import sha256

TRAIN_N, DEV_N, TEST_N = 1024, 100, 500
CAP, SEED, BATCH, TBPTT = 64, 811, 8, 8
EPOCHS, PATIENCE = 30, 7
VALUE_EPOCHS = 18


def setup():
    if not torch.cuda.is_available():
        raise RuntimeError("The study needs a scheduled CUDA device")
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return torch.device("cuda:0")


def groups():
    # Only reuse the patient list. No legacy experiment directory is accessed.
    c = lock_cohort(ROOT / "configs/student_1024.yaml", ROOT / "configs/splits/split.yaml")
    cases = c["cases"]
    names = dict(train=cases["train"], val=cases["development"][104:204], test=cases["test"])
    if [len(v) for v in names.values()] != [TRAIN_N, DEV_N, TEST_N]:
        raise ValueError("Cohort mismatch")
    return names


def frame_data(data, group, name, cap):
    with h5py.File(data / group / name) as f:
        n = len(f["data/image"])
    if n < 4:
        raise ValueError((group, name, n))
    return torch.from_numpy(read_frames({"data_root": data}, group, name, min(n, cap) if cap else n)[..., 0])


def dataset(data, names):
    result = {}
    for role, cap in (("train", CAP), ("val", None)):
        batch = []
        for i, name in enumerate(names[role]):
            batch.append(frame_data(data, role, name, cap))
            if i % 256 == 0:
                print("READ", role, i + 1, flush=True)
        result[role] = batch
        print("READY", role, len(batch), sum(map(len, batch)), flush=True)
    return result["train"], result["val"]


def save(path, v):
    tmp = path.with_suffix(".partial")
    torch.save(v, tmp)
    os.replace(tmp, path)


def load(path, d="cpu"):
    return torch.load(path, map_location=d, weights_only=True)


def table(path, rows):
    tmp = path.with_suffix(".writing")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def batch_data(cases, device):
    lengths = torch.tensor(list(map(len, cases)), device=device)
    frames = nn.utils.rnn.pad_sequence(cases, batch_first=True).to(device)
    return frames, lengths


def order(batch, length, gen, device):
    # A block covers each angle once, every frame has the same budget. Half
    # of training clips use the fixed jump and the others noncanonical orders.
    blocks = (length + 7) // 8
    r = torch.rand((batch, blocks, 8), generator=gen, device=device)
    r[:, 0, 0] = -1.
    fixed = (3 * torch.arange(8, device=device)) % 8
    keep = torch.rand((batch, 1, 1), generator=gen, device=device) < .5
    return torch.where(keep, fixed, r.argsort(-1)).flatten(1)[:, :length]


def mse(a, b):
    return (a - b).square().mean((1, 2))


def run_batch(model, optimizer, x, lengths, rng, amp=False):
    batch, n = x.shape[:2]
    phases = order(batch, n, rng, x.device)
    b = s = None
    terms = x.new_zeros(8)
    updates = 0
    labels = low(x)
    for first in range(0, n, TBPTT):
        optimizer.zero_grad(set_to_none=True)
        block = x.new_zeros(8)
        for t in range(first, min(n, first + TBPTT)):
            m = mask_of(phases[:, t])
            obs = reveal(x[:, t], m)
            noise = rng_noise(x, rng)
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp):
                b, s, late, pred, ctx = model.receive(obs, m, b, s, noise, t)
                valid = (t < lengths).float()
                nxt = (t + 1 < lengths).float()
                target = torch.stack([labels[:, t], labels[:, min(t + 1, n - 1)]], 1)
                eps = torch.randn(target.shape, device=x.device, generator=rng) * (.16 if t == 0 else .12)
                tau = torch.rand(batch, device=x.device, generator=rng)
                aux = model.belief.losses(b, ctx, m, target, nxt, eps, tau)
                # No clean image or conditional FM training sample propagates to the next state.
                b = Belief(*(v.detach() for v in b))
                now = mse(s.image, x[:, t]) * 8 / 7
                back = mse(late, x[:, t - 1]) * 8 / 7 if t >= 2 else now * 0
                prior = mse(pred, x[:, t]) if t else now * 0
                values = torch.cat([aux, torch.stack([now, back, prior, valid], 1)], 1)
                block = block + (values * valid[:, None]).sum(0)
        weights = block.new_tensor([1., 1., .10, .10, 1., 1., .1])
        loss = (block[:7] * weights).sum() / block[7].clamp_min(1)
        if not torch.isfinite(loss):
            raise FloatingPointError("native joint loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        s = s.truncated()
        terms += block.detach()
        updates += 1
    return terms, updates


def psnr(y, x):
    return 10 * torch.log10(4 / mse(y, x).clamp_min(1.e-12))


@torch.no_grad()
def validate(model, dev, d, policy=None):
    # Comparable common interior, equal video weighting and unchanged seeds.
    model.eval()
    scores = []
    ordered = sorted(dev, key=len)
    for i in range(0, len(dev), BATCH):
        x, lengths = batch_data(ordered[i:i+BATCH], d)
        rng = torch.Generator(device=d).manual_seed(43210 + i)
        q = x.new_zeros(len(x), 4)
        b = s = None
        for t in range(x.shape[1]):
            phase = jump(t, len(x), d) if policy is None or t == 0 else policy.plan(b, t)
            m = mask_of(phase)
            b, s, u, _, _ = model.receive(reveal(x[:, t], m), m, b, s, rng_noise(x, rng), t)
            if t >= 1:
                q[:, 0] += psnr(s.image, x[:, t]) * (t < lengths - 1)
                q[:, 2] += mse(b.current.mean(1), low(x[:, t])) * (t < lengths - 1)
                q[:, 3] += b.current.std(1, unbiased=False).mean((1, 2)) * (t < lengths - 1)
            if t >= 2:
                q[:, 1] += psnr(u, x[:, t - 1]) * (t < lengths)
        scores.append(q / (lengths[:, None] - 2))
    v = torch.cat(scores).mean(0).cpu().numpy()
    if not np.isfinite(v).all():
        raise FloatingPointError("development")
    return v.tolist()


def fit(model, train, dev, out, d, sig, amp):
    path = out / "system-latest.pt"
    selected = out / "system-best.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=2.e-4, weight_decay=1.e-4)
    history, updates, highest, reference, bad = [], 0, -1.e9, -1.e9, 0
    if path.exists():
        state = load(path, d)
        if state["signature"] != sig:
            raise ValueError("checkpoint mismatch")
        model.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        history, updates = state["curve"], state["updates"]
        highest, reference, bad = state["highest"], state["reference"], state["bad"]
    for e in range(len(history) + 1, EPOCHS + 1):
        if bad >= PATIENCE:
            break
        model.train()
        lr = float(.00001 + .000095 * (1 + math.cos(math.pi * (e - 1) / (EPOCHS - 1))))
        opt.param_groups[0]["lr"] = lr
        plan = np.random.default_rng([SEED, e]).permutation(len(train)).tolist()
        rng = torch.Generator(device=d).manual_seed(SEED * 1000 + e)
        terms = torch.zeros(8, device=d)
        start = time.monotonic()
        for i in range(0, len(plan), BATCH):
            x, lengths = batch_data([train[k] for k in plan[i:i+BATCH]], d)
            loss, steps = run_batch(model, opt, x, lengths, rng, amp)
            terms += loss
            updates += steps
            if i == 0 or (i + BATCH) % 256 == 0:
                print("JOINT_FIT", e, i + len(x), "videos", int(terms[-1]), "frames",
                      round(time.monotonic() - start, 1), "s", flush=True)
        if int(terms[-1]) != sum(map(len, train)):
            raise ValueError("training coverage")
        end = time.monotonic()
        now, lag, mean_error, spread = validate(model, dev, d)
        db = (now + lag) / 2
        values = (terms[:-1] / terms[-1]).tolist()
        row = dict(epoch=e, train_s=end-start, val_s=time.monotonic()-end,
                   lr=lr, updates=updates, frames=int(terms[-1]),
                   fm=values[0], anchor=values[1], crps=values[2], local=values[3],
                   immediate=values[4], delayed=values[5], forecast=values[6],
                   now=now, lag=lag, val=db, belief_mse=mean_error, spread=spread)
        history.append(row)
        if db > reference + .005:
            reference, bad = db, 0
        else:
            bad += 1
        if db > highest:
            highest = db
            save(selected, dict(net=model.state_dict(), epoch=e, val=db, signature=sig))
        save(path, dict(net=model.state_dict(), opt=opt.state_dict(), curve=history,
                        updates=updates, highest=highest, reference=reference, bad=bad, signature=sig))
        table(out / "system.csv", history)
        print("JOINT_DEV", json.dumps(row), "patience", bad, flush=True)
    best = load(selected, d)
    if best["signature"] != sig or best["val"] != highest:
        raise ValueError("selection mismatch")
    model.load_state_dict(best["net"])
    model.eval().requires_grad_(False)
    return {"epoch": best["epoch"], "val": highest, "sha256": sha256(selected)}


@torch.no_grad()
def bank(model, videos, device, seed):
    """Sample pre-action states within blocks and at boundaries. Branch on a copy."""
    xs, outcomes, unavailable = [], [], []
    gen = torch.Generator(device=device).manual_seed(seed)
    for i in range(0, len(videos), BATCH):
        x, lengths = batch_data(videos[i:i+BATCH], device)
        seq = order(len(x), x.shape[1], gen, device)
        b = s = None
        for t in range(x.shape[1]):
            eps = rng_noise(x, gen)
            # Rotate the probe within each 8-frame block, skipping forced last decisions.
            point = 1 + ((i // BATCH + t // 8) % 6)
            if (t % 8 == point or (t > 0 and not t % 8 and (i // BATCH + t // 8) % 3 == 0)):
                valid = lengths > t
                if valid.any():
                    now, lag = all_actions(model, b, s, x[:, t], x[:, t - 1], eps, t)
                    xs.append(features(b)[valid].cpu())
                    outcomes.append(torch.stack([now, lag], 2)[valid].cpu())
                    block = b.seen if t % 8 else torch.zeros_like(b.seen)
                    unavailable.append(block[valid].cpu())
            mask = mask_of(seq[:, t])
            b, s, _, _, _ = model.receive(reveal(x[:, t], mask), mask, b, s, eps, t, False)
        if i == 0 or (i + BATCH) % 128 == 0:
            print("ACTION_BANK", i + len(x), "videos", flush=True)
    return tuple(torch.cat(v) for v in (xs, outcomes, unavailable))


def center(x, ok):
    return (x - (x * ok).sum(1, keepdim=True) / ok.sum(1, keepdim=True)) * ok


def fit_value(policy, model, train, dev, out, d, sig):
    """Train on realized *relative* joint gains, lock using autonomous dev streams."""
    p = out / "policy-best.pt"
    if (out / "policy-locked.json").exists():
        locked = json.loads((out / "policy-locked.json").read_text(encoding="utf-8"))
        if sha256(p) != locked["sha256"] or locked["signature"] != sig:
            raise ValueError("value resume")
        policy.load_state_dict(load(p, d)["net"])
        return locked
    source = out / "training-probes.pt"
    if not source.exists():
        save(source, dict(sig=sig, data=bank(model, train, d, 81945)))
    pairs = load(source, d)
    if pairs["sig"] != sig:
        raise ValueError("different model for the candidate labels")
    cond, outcomes, avoid = pairs["data"]
    if not torch.isfinite(cond).all() or not torch.isfinite(outcomes).all() or avoid.sum(1).max() > 6:
        raise ValueError("invalid labels")
    ok = ~avoid
    reward = outcomes.sum(2)
    y = center(reward, ok)
    scale = y[ok].square().mean().sqrt().clamp_min(1e-8)
    y = y / scale
    opt = torch.optim.AdamW(policy.parameters(), lr=.001)
    curve, best, bad = [], -1e9, 0
    for epoch in range(1, VALUE_EPOCHS + 1):
        plan = np.random.default_rng([epoch, SEED]).permutation(len(cond)).tolist()
        policy.train()
        total = 0.
        for i in range(0, len(plan), 128):
            ix = plan[i:i+128]
            v = center(policy(cond[ix]), ok[ix])
            loss = (v - y[ix]).square().sum() / ok[ix].sum()
            if not torch.isfinite(loss):
                raise FloatingPointError("action loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(ix)
        policy.eval()
        current, lag, _, _ = validate(model, dev, d, policy)
        score = (current + lag) / 2
        curve.append(dict(epoch=epoch, loss=total/len(plan), now=current, lag=lag, val=score))
        if score > best:
            save(p, dict(net=policy.state_dict(), epoch=epoch, val=score, signature=sig))
            best, bad = score, 0
        else:
            bad += 1
        table(out / "policy.csv", curve)
        print("ACTION_DEV", curve[-1], flush=True)
        if bad >= 5:
            break
    chosen = load(p, d)
    policy.load_state_dict(chosen["net"])
    locked = dict(signature=sig, epoch=chosen["epoch"], val=best, sha256=sha256(p),
                  probe_states=len(cond), alternatives_per_state=8, scale=float(scale))
    atomic_json(out / "policy-locked.json", locked)
    return locked


def entry(out, data):
    from .native_evaluate import test_full, Live, check_live
    start = time.monotonic()
    d = setup()
    names = groups()
    revision = (out / "revision.txt").read_text().strip()
    amp = torch.cuda.is_bf16_supported(including_emulation=False)
    model = NativeSystem().to(d)
    policy = PhaseValue().to(d)
    lock = dict(revision=revision, seed=SEED, train_count=TRAIN_N, cap=CAP, dev_count=DEV_N,
                test_count=TEST_N, names=digest(names), teacher=False, reader="Dual-predict-random",
                batch=BATCH, tbptt=TBPTT, epochs=EPOCHS, patience=PATIENCE, value_limit=VALUE_EPOCHS,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                train_bf16=amp, evaluation="FP32 TF32 off", actions="one phase per frame without replacement",
                parameters={k:sum(p.numel() for p in m.parameters()) for k,m in
                            (("flow",model.belief),("reader",model.reader),("policy",policy))})
    sig = digest(lock)
    if (out / "protocol.json").is_file():
        if digest(json.loads((out / "protocol.json").read_text(encoding="utf8"))) != sig:
            raise ValueError("run identity")
    atomic_json(out / "protocol.json", lock)
    atomic_json(out / "cohort.json", names)
    print("NATIVE_START", lock, flush=True)
    # Detect CUDA support/alias problems before the expensive first epoch.
    with torch.no_grad():
        model.eval()
        policy.eval()
        check_live(Live(model, policy, d, True), Live(model, policy, d, False),
                   torch.rand(18, 112, 112, device=d) * 2 - 1)
    print("PRETRAIN_GRAPH_OK", flush=True)
    train, dev = dataset(data, names)
    selection = fit(model, train, dev, out, d, sig, amp)
    p = fit_value(policy, model, train, dev, out, d, digest([sig, selection]))
    del train, dev
    policy.eval().requires_grad_(False)
    chosen = dict(system=selection, policy=p, local_kernel=model.belief.kernel.detach().flatten().tolist())
    atomic_json(out / "selection.json", chosen)
    print("SELECTION", chosen, flush=True)
    test_full(out, data, names["test"], model, policy, d, digest([sig, chosen]))
    keys = ["protocol.json", "system.csv", "policy.csv", "selection.json",
            "cases.csv", "paired.csv", "performance.csv", "mechanism.csv", "timing.csv"]
    receipt = dict(sha256={key:sha256(out / key) for key in keys},
                   wall_seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
    atomic_json(out / "complete.json", receipt)
    print("NATIVE_BELIEF_OK", receipt, flush=True)


if __name__ == "__main__":
    entry(Path(sys.argv[1]), Path(sys.argv[2]))
