"""Full OCMR training. Paired, sealed multi-phase plans receive final cine credit."""
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from collections import defaultdict

import torch
from torch.nn import functional as F

from .cycle import high_band, quality_loss
from .physics import adj, encode
from .run import (INDEX, SEED, batches, dump, encode_mask, key_seed, macro, metrics,
                  norm, save, sha, table)
from .transport import System, Schedule, energy_score


HORIZON_TASKS = ("horizon", "horizon-open")
TASKS = ("transport", "redraw", *HORIZON_TASKS)
RATES = (16, 8, 4)
EPOCHS, MIN_EPOCHS, PATIENCE = 100, 24, 15
TERMS = ("quality", "flow_mse", "energy", "risk_aux", "policy", "relative_gap")


def epoch_plan(rows, epoch, flexible_start=False):
    """A complete cine per update. Every slice sees all endpoints over eight epochs."""
    plan = []
    for i, row in enumerate(rows):
        r = (8, 4, 8, 4, 16, 4, 8, 4)[(epoch-1+i) % 8]
        sched = Schedule(row["width"], r)
        seed = key_seed(row["key"]) + 1000003*epoch
        start = 1 if flexible_start else 2
        probe = (random.Random(seed).randrange(start, sched.beats+1)
                 if sched.beats >= start else None)
        plan.append((row, sched, seed, probe))
    random.Random(SEED+epoch).shuffle(plan)
    return plan


def line_target(data, old):
    # Auxiliary labels only. Do not feed them to the policy or any ODE call.
    pred = encode(old.belief.particles.detach().mean(1), old.tape.sens)
    err = (data - pred).abs().square().sum(1).mean(1).sqrt()
    return torch.log1p(20*err)


def loss_at(system, point, truth):
    image, _ = system.reconstruct(point)
    return quality_loss(image, truth).mean()


@torch.no_grad()
def alternate(system, point, data, geometry, schedule, seed, probe, temperature, truth):
    # Branch from the exact same posterior. Only the random action at the
    # probed sweep changes. Later actions are replanned using that branch's tape.
    if probe == 1:
        point, _ = system.cold(data, schedule, seed, geometry, seed+701, temperature)
    for j in range(max(probe, 2), schedule.beats+1):
        draw = seed+700+j if j == probe else None
        point, _ = system.step(data, point, geometry, schedule.q, seed, draw, temperature,
                               schedule=schedule)
    return loss_at(system, point, truth)


def training_loss(system, raw, meta, schedule, seed, probe, epoch):
    schedule = system.protocol(schedule)
    start = 1 if system.flexible_start else 2
    if raw.shape[1] != 1 or (schedule.beats >= start and
            (probe is None or not start <= probe <= schedule.beats)) or (
            schedule.beats < start and probe is not None):
        raise ValueError("one cine and a valid adaptive sweep required")
    _, y, truth = norm(raw, schedule)
    data = y[:, 0]
    temperature = max(.18, .60 - .015*epoch)
    point, bridge = system.cold(data, schedule, seed, meta,
                                seed+301 if probe == 1 else None, temperature)
    if probe == 1:
        other = alternate(system, None, data, meta, schedule, seed, probe, temperature, truth)
        joint = point.action.logp.sum()/math.sqrt(len(data)*(schedule.q-schedule.acs))
    # These labels use the fixed ACS coil basis. The closed loop has no GT input.
    target = adj(data, point.tape.sens)
    flow = system.flow.matching(bridge, target, seed)
    energy = energy_score(point.belief.particles, target)
    zero = flow.new_zeros(())
    risk, policy, relative = zero, zero, zero
    for j in range(2, schedule.beats+1):
        old = point
        draw = seed+300+j if j == probe else None
        point, bridge = system.step(data, old, meta, schedule.q, seed, draw, temperature,
                                    schedule=schedule)
        if j == probe:
            other = alternate(system, old, data, meta, schedule, seed, probe, temperature, truth)
            joint = point.action.logp.sum()/math.sqrt(len(data)*schedule.q)
        flow = flow + system.flow.matching(bridge, target, seed+31*j)
        energy = energy + energy_score(point.belief.particles, target)
        free = ~old.tape.mask
        risk = risk + F.smooth_l1_loss(point.action.predicted[free], line_target(data, old)[free])
    cost = loss_at(system, point, truth)
    # Score-function gradient of whole-trajectory cost. The independently sampled
    # plan is a baseline. No surrogate gradients through unmeasured lines.
    if probe is not None:
        relative = (cost.detach()-other)/other.clamp_min(1e-6)
        policy = relative*joint
    if schedule.beats > 1:
        risk = risk/(schedule.beats-1)
    flow, energy = flow/schedule.beats, energy/schedule.beats
    loss = cost + 2.*flow + .25*energy + .025*risk + .08*policy
    return loss, torch.stack((cost, flow, energy, risk, policy, relative)).detach()


def details(point):
    tape, belief = point.tape, point.belief
    horizon = point.action.horizon if point.action is not None else None
    state = dict(completed=horizon.completed, remaining=horizon.remaining,
                 remaining_lines=horizon.remaining*horizon.q) if horizon else None
    mask, delta = tape.mask, tape.last
    band = high_band(mask.size(-1), mask.device)
    return dict(sweep=tape.sweep, before_plan=state,
                high_new=delta[:, band].float().sum(1).mean().item(),
                unique_ky=int(mask.any(0).sum()), unique_new=int(delta.any(0).sum()),
                spread=belief.particles.std(1, correction=0).mean().item(),
                measured_innovation=belief.correction.abs().mean().item(),
                displacement=(belief.particles.mean(1)-belief.previous).abs().mean().item(),
                new_mask=encode_mask(delta[:, None]))


def stop_points(system, data, meta, schedules, seed, testing):
    """Only the legacy shared policy can reuse an intermediate endpoint."""
    if system.budgeted:
        for sched in schedules:
            path = []
            for point in system.acquire(data, meta, sched, seed):
                if testing:
                    path.append(details(point))
                if point.action is not None:
                    state = point.action.horizon
                    if state is None or state.remaining != sched.beats-point.tape.sweep+1:
                        raise RuntimeError("incorrect policy horizon")
            yield sched, point, path
    else:
        path = []
        for point in system.acquire(data, meta, schedules[-1], seed):
            if testing:
                path.append(details(point))
            for sched in schedules:
                if sched.beats == point.tape.sweep:
                    yield sched, point, list(path)


@torch.no_grad()
def assess(system, folder, rows, dev, testing=False):
    system.eval()
    stats = defaultdict(list)
    records = []
    for (row,), raw, meta in batches(folder, [[r] for r in rows], dev):
        schedules = [system.protocol(Schedule(row["width"], r)) for r in RATES]
        if len({x.beats for x in schedules}) != len(RATES):
            raise ValueError("these budgets would duplicate an endpoint")
        if len({s.acs for s in schedules}) != 1:
            raise ValueError("all rates must pay for their common calibration")
        _, y, truth = norm(raw, schedules[0])
        seed = key_seed(row["key"])
        for sched, point, path in stop_points(system, y[:, 0], meta, schedules, seed, testing):
            tape = point.tape
            if tape.sweep != sched.beats or (tape.mask.sum(1) != sched.k).any():
                raise RuntimeError("incorrect line count")
            image, fit = system.reconstruct(point)
            dc = torch.where(tape.mask[:, None, None], fit[:, 0]-y[:, 0], 0.).abs().max()
            if dc.item() != 0:
                raise RuntimeError("measured data lost")
            values = metrics(image[:, 0], truth[:, 0], truth.max().clamp_min(1e-9))
            if not all(math.isfinite(v) for v in values.values()):
                raise RuntimeError("invalid metrics")
            stats[str(sched.r)].append(dict(group=row["group"], actual_R=sched.w/sched.k, **values))
            if testing:
                records.append(dict(key=row["key"], group=row["group"], scanner=row["scanner"],
                                    view=row["view"], frames=len(y), repeats=row["averages"],
                                    readouts=len(y)*sched.k*row["averages"], seed=seed,
                                    **sched.info(), path=list(path), full=values, dc=dc.item()))
    keys = ("psnr", "ssim", "mae", "nmse", "temporal_mae", "actual_R")
    if any(len(stats[str(r)]) != len(rows) for r in RATES):
        raise RuntimeError("missing validation or test endpoint")
    return {r: {k: macro(v, k) for k in keys} for r, v in stats.items()}, records


def check_split(split):
    seen = set()
    for name in ("train", "val", "test"):
        rows = split[name]
        groups = {v["group"] for v in rows}
        if not groups or seen & groups:
            raise ValueError("empty or overlapping source files")
        seen |= groups
        for row in rows:
            if [Schedule(row["width"], r).beats for r in RATES] != [1, 2, 4]:
                raise ValueError("incompatible cine grid")
    return {s: [len({v["group"] for v in rows}), len(rows), sum(v["frames"] for v in rows)]
            for s, rows in split.items()}


@torch.no_grad()
def compare_budgets(system, folder, rows, dev):
    """Post-lock validation only. Change the planned horizon, not the paid cost.

    First measure the two-beat result for either plan. Then allow two further
    sweeps under the four-beat policy on each branch's own returned data.
    No reward or image from this diagnostic is sent back into acquisition.
    """
    system.eval()
    pairs = []
    for (row,), raw, meta in batches(folder, [[r] for r in rows], dev):
        one, short, long = [system.protocol(Schedule(row["width"], r)) for r in RATES]
        _, y, truth = norm(raw, one)
        data, seed = y[:, 0], key_seed(row["key"])
        def after_two(sched):
            initial, _ = system.cold(data, sched, seed, meta)
            point, _ = system.step(data, initial, meta, sched.q, seed, schedule=sched)
            return initial.tape.last, point

        def scores(point):
            image, _ = system.reconstruct(point)
            return metrics(image[:, 0], truth[:, 0], truth.max().clamp_min(1e-9))

        def finish(point):
            while point.tape.sweep < long.beats:
                point, _ = system.step(data, point, meta, long.q, seed, schedule=long)
            return scores(point)

        def same(a, b):
            return (a & b).sum(-1).float().mean().item()

        first16 = system.cold(data, one, seed, meta)[0]
        m8, a = after_two(short)
        m4, b = after_two(long)
        match = dict(first_16_8=same(first16.tape.mask, m8), first_8_4=same(m8, m4),
                     second_8_4=same(a.tape.last, b.tape.last),
                     total_two_8_4=same(a.tape.mask, b.tape.mask))
        a2, b2 = scores(a), scores(b)
        a4, b4 = finish(a), finish(b)
        # Positive deltas favour conditioning on the true stopping budget.
        pairs.append(dict(key=row["key"], group=row["group"], q=short.q, acs=short.acs,
                          overlap=match, short_2=a2, long_2=b2, short_then_long_4=a4, long_4=b4,
                          second_overlap_fraction=match["second_8_4"]/short.q,
                          psnr_8=a2["psnr"]-b2["psnr"], psnr_4=b4["psnr"]-a4["psnr"],
                          ssim_8=a2["ssim"]-b2["ssim"], ssim_4=b4["ssim"]-a4["ssim"]))
    if len(pairs) != len(rows):
        raise ValueError("incomplete budget comparison")
    return dict(split="val", pairs=pairs, source_macro={
        k: macro(pairs, k) for k in ("second_overlap_fraction", "psnr_8", "psnr_4", "ssim_8", "ssim_4")})


def train(system, out, split, spec, dev):
    folder = out.parent/"pack"
    optim = torch.optim.AdamW(system.parameters(), lr=3e-4, weight_decay=1e-4)
    history = []
    best, at, skip, updates = -math.inf, 0, 0, 0
    total = [0.]*len(TERMS)
    if (out/"resume.pt").exists():
        state = torch.load(out/"resume.pt", weights_only=True, map_location="cpu")
        if state["spec"] != spec:
            raise ValueError("resume mismatch")
        system.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        best, at, skip, updates, history, total = (
            state[k] for k in ("best", "at", "skip", "updates", "history", "total"))
        del state

    def checkpoint(n, values):
        save(dict(spec=spec, model=system.state_dict(), optim=optim.state_dict(),
                  best=best, at=at, updates=updates, history=history, skip=n, total=values),
             out/"resume.pt")

    for epoch in range(len(history)+1, EPOCHS+1):
        if epoch > MIN_EPOCHS and epoch-1-at >= PATIENCE:
            break
        system.train()
        start = time.perf_counter()
        plan = epoch_plan(split["train"], epoch, system.flexible_start)
        sums = torch.tensor(total, device=dev)
        for i, ((row,), raw, meta) in enumerate(batches(folder, [[x[0]] for x in plan[skip:]], dev), skip):
            expected, schedule, seed, probe = plan[i]
            if expected["key"] != row["key"]:
                raise ValueError("data order mismatch")
            optim.zero_grad(set_to_none=True)
            loss, terms = training_loss(system, raw, meta, schedule, seed, probe, epoch)
            if not torch.isfinite(terms).all():
                raise ValueError("nonfinite training terms")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(system.parameters(), 1., error_if_nonfinite=True)
            updates += 1
            progress = updates/(len(plan)*EPOCHS)
            scale = .1+.45*(1+math.cos(math.pi*progress))
            optim.param_groups[0]["lr"] = 3e-4*min(updates/75, 1.)*scale
            optim.step()
            sums += terms
            if i == 0 or (i+1) % 16 == 0:
                if i+1 < len(plan):
                    checkpoint(i+1, sums.tolist())
                print("epoch", epoch, i+1, len(plan), "updates", updates,
                      "losses", (sums/(i+1)).tolist(), "peak", torch.cuda.max_memory_allocated())
        skip, total = 0, [0.]*len(TERMS)
        train_s = time.perf_counter()-start
        val, _ = assess(system, folder, split["val"], dev)
        score = .5*(val["4"]["psnr"]+val["8"]["psnr"])
        if score > best:
            best, at = score, epoch
            save(system.state_dict(), out/"best.pt")
        print("epoch", epoch, "score", score, "best", at, val)
        history.append(dict(epoch=epoch, updates=updates, train_s=train_s,
                            val_s=time.perf_counter()-start-train_s,
                            terms=dict(zip(TERMS, (sums/len(plan)).tolist())), score=score, val=val))
        dump(out/"history.json", history)
        checkpoint(0, total)
    digest = sha(out/"best.pt")
    system.load_state_dict(torch.load(out/"best.pt", weights_only=True, map_location=dev))
    dump(out/"lock.json", dict(sha=digest, epoch=at, val=best))
    if system.budgeted:
        comparison = compare_budgets(system, folder, split["val"], dev)
        dump(out/"validation_budget_pairs.json", comparison)
        print("post-lock budget comparison", comparison["source_macro"])
    test, records = assess(system, folder, split["test"], dev, testing=True)
    if digest != sha(out/"best.pt"):
        raise RuntimeError("test weights changed")
    dump(out/"test.json", records)
    dump(out/"ok.json", dict(**spec, weights=digest, epoch=at, updates=updates, val=best,
                             test=test, records=len(records), peak_bytes=torch.cuda.max_memory_allocated()))


def run(task, out):
    if task not in TASKS or out.name != task or out.is_symlink() or (out/"ok.json").exists():
        raise ValueError("unknown task or unsafe output")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 GPU required")
    dev = torch.device("cuda")
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    split = table(out.parent)
    sizes = check_split(split)
    system = System(redraw=(task == "redraw"), budgeted=(task in HORIZON_TASKS),
                    flexible_start=(task == "horizon-open")).to(dev)
    spec = dict(task=task, revision=os.environ.get("M31_REV", "local"), index=INDEX,
                splits=sizes, seed=SEED, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                source="cold once, then same trajectories" if not system.flow.redraw
                       else "warm conditional redraw from marginal complex mean and scale",
                budget="q=ceil(Ny/16) per phase every sweep including ACS, ceil(Ny/(target_R*q)) sweeps",
                planning=("independent closed loops, policy FiLM, known remaining sweeps"
                          if system.budgeted else "one shared trajectory"),
                calibration=("max(4,ceil(.04*Ny)) fixed, rest learned before returns"
                             if system.flexible_start else "first q fixed central lines"),
                setting="retrospective, phase-binned, repeat-averaged, all coils, fixed ACS basis",
                endpoints=list(RATES), selector="mean of source-macro validation PSNR at nominal 8 and 4",
                max_epochs=EPOCHS, minimum_epochs=MIN_EPOCHS, patience=PATIENCE,
                particles=system.flow.k, steps=[4, 2], reader=dict(width=24, cascades=6, cg=3),
                parameters={n: sum(p.numel() for p in a.parameters()) for n, a in system.named_children()})
    out.mkdir(exist_ok=True)
    if (out/"spec.json").exists() and json.loads((out/"spec.json").read_text()) != spec:
        raise ValueError("output belongs to another training run")
    print(spec)
    dump(out/"spec.json", spec)
    train(system, out, split, spec, dev)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
