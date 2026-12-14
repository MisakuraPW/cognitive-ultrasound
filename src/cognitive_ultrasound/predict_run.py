"""One Slurm job: archive-only starts, forecast fitting, development lock and P1--7."""

import sys
from pathlib import Path
import torch
import numpy as np
from .belief_adapt import Adapted
from .belief_lock import locked, bind, TEACHER, WEIGHT, VAL
from .fast_belief.runner import configure, environment, load, save, checkpoint, restore
from .student_flow import StudentFlow
from .student_protocol import (
    artifact,
    committed,
    commit_array,
    archive_arrays,
    frames_for,
)
from .student_full_val import read_case as val_cold
from .hybrid_contract import official_seed
from .speedbench import fingerprint
from .preparation.common import atomic_json, read_json, digest
from .provenance import sha256
from .predict_core import (
    FutureFlow,
    generator,
    normal,
    depth_chart,
    chart,
    cold,
    packed,
    integrate,
    tick,
    trajectory,
    reveal,
    crps_parts,
    HORIZONS,
)
from .predict_evaluate import evaluate

WEIGHTS = {
    "f0": WEIGHT,
    "f1": "98a28abf5ac9207cb6663138e27fa6b6d05681d4caebf46e8e75aff4db0067e3",
    "f2": "3e6e4daeb96edfe5fd4302f9f6fda1ef362bcb2b34c5c87ebe37eeae21868bd4",
}
EPOCHS = 8
PILOT = 8


def split(c, v):
    train = c["groups"]["train"]
    val = v["cases"]
    if (
        len(set(train)) != 1024
        or len(train) != 1024
        or len(val) != 100
        or len(set(val)) != 100
        or set(train) & set(val)
        or set(c["groups"]["test"]) & set(train + val)
    ):
        raise ValueError("cohort overlap")
    return train, val[:32], val[32:]


def frozen(base, device):
    prior = load(base / "selected.pt")["model"]
    f0 = StudentFlow("a-large", stable=True)
    f0.load_state_dict(prior, strict=True)
    models = {"f0": f0}
    for tag, job in (("f1", 1954910), ("f2", 1954911)):
        root = base.parent / f"flow-student-belief-{tag}-{job}"
        receipt = read_json(root / "model_run.json")
        if (
            receipt["teacher"] != TEACHER
            or receipt["initial"] != WEIGHT
            or receipt["validation"] != VAL
            or sha256(root / "selected.pt") != WEIGHTS[tag]
            or read_json(root / "complete.json")["weight"] != WEIGHTS[tag]
        ):
            raise ValueError("Student identity changed")
        net = Adapted(tag, prior)
        net.load_state_dict(load(root / "selected.pt")["model"], strict=True)
        models[tag] = net
    return {k: m.to(device).eval().requires_grad_(False) for k, m in models.items()}


def source(root, c, data, name, dev=False):
    if dev:
        a = val_cold(root, c, data, name)
    else:
        path = artifact(root, "teacher", "train", name)
        if (
            not committed(path)
            or fingerprint(data / "train" / name) != c["files"][name]["file"]
        ):
            raise IOError(name)
        with np.load(path, allow_pickle=False) as f:
            a = {
                k: f["cold_" + k]
                for k in ("mask", "measurement", "resume_posterior_samples", "seed")
            }
        a.update(
            mask=a["mask"][None],
            measurements=a["measurement"][:, a["mask"], 0].T[None],
            posterior=a["resume_posterior_samples"][..., -1][None],
        )
    if int(a["seed"]) != official_seed(c["seed"], name):
        raise ValueError("Wrong cold seed")
    x = frames_for(data, "validation" if dev else "train", name)[..., 0]
    mask = a["mask"][:1]
    y = np.where(mask[:, None], x[:1], 0.0)
    if (
        not np.array_equal(y.transpose(0, 2, 1)[mask], a["measurements"][0])
        or len(x) != c["files"][name]["count"]
        or len(x) < 10
        or mask.sum() != 14
    ):
        raise ValueError("Invalid cold measurement or clip")
    return (x, a["posterior"][:1], mask, y)


def tensors(source, device):
    x, *starts = [torch.as_tensor(a, device=device) for a in source]
    return x, starts


@torch.no_grad()
def train_shard(model, examples, names, device):
    # Sort by length upstream. Padding never enters a valid frame or another batch member.
    frames, pairs, mask, y = zip(*examples)
    lens = list(map(len, frames))
    x = torch.as_tensor(
        np.stack(
            [np.pad(f, ((0, max(lens) - len(f)), (0, 0), (0, 0))) for f in frames]
        ),
        device=device,
    )
    p, m, y = [
        torch.as_tensor(np.concatenate(a), device=device) for a in (pairs, mask, y)
    ]
    rngs = [generator(device, n, "online") for n in names]
    h = torch.cat(
        [
            cold(model, p[i : i + 1], m[i : i + 1], y[i : i + 1], 4, r)
            for i, r in enumerate(rngs)
        ]
    )
    zs = []
    ms = []
    for t in range(max(lens)):
        if t:
            m = model.action(h)
            eps = packed(
                model,
                torch.cat(
                    [
                        torch.randn(1, 4, 56, 112, device=device, generator=r)
                        for r in rngs
                    ]
                ),
            )
            h = integrate(model, h, reveal(x[:, t], m), m, eps)
        zs.append(chart(model, h))
        ms.append(m)
    z = torch.stack(zs, 1)
    masks = torch.stack(ms, 1)
    if not (masks.sum(-1) == 14).all() or not torch.isfinite(z).all():
        raise ValueError("Bad train trace")
    g = np.random.default_rng(int(digest(names)[:16], 16))
    idx = np.repeat(np.arange(len(names)), 12)
    horizons = np.tile([1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 1, 1], len(names))
    times = np.array([g.integers(1, lens[j] - h) for j, h in zip(idx, horizons)])
    truth = depth_chart(x)
    result = dict(
        z=z[idx, times],
        prev=z[idx, times - 1].mean(1),
        m=masks[idx, times],
        y=truth[idx, times + horizons],
        h=torch.tensor(horizons, device=device),
        t=torch.tensor(times, device=device),
    )
    return {k: v.cpu().numpy() for k, v in result.items()}


def cache(model, root, c, data, train, out, device):
    order = sorted(train, key=lambda n: c["files"][n]["count"])
    chunks = []
    for i in range(0, len(order), 8):
        names = order[i : i + 8]
        path = out / "frozen" / f"{i}.npz"
        if not committed(path):
            t = tick(device)
            a = train_shard(
                model, [source(root, c, data, n) for n in names], names, device
            )
            seconds = tick(device) - t
            frames = sum(c["files"][n]["count"] for n in names)
            commit_array(path, a, names=names, seconds=seconds, frames=frames)
            if i % 64 == 0:
                print(
                    "TRAIN_CACHE",
                    i + len(names),
                    frames / seconds,
                    "frames/s",
                    peak(device),
                    "peak bytes",
                    flush=True,
                )
        else:
            if read_json(path.with_suffix(".json"))["names"] != names:
                raise ValueError("Sampling changed")
            a = archive_arrays(path)
        chunks.append(a)
    return {
        k: torch.from_numpy(np.concatenate([a[k] for a in chunks])) for k in chunks[0]
    }


def peak(device):
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0


@torch.no_grad()
def development(model, root, v, data, names, out, device):
    rows = []
    for n in names:
        path = out / "dev" / (n + ".npz")
        if not committed(path):
            x, init = tensors(source(root, v, data, n, True), device)
            z, m, _ = trajectory(model, x, init, n)
            commit_array(
                path,
                dict(
                    z=z.cpu().numpy(), m=m.cpu().numpy(), y=depth_chart(x).cpu().numpy()
                ),
                case=n,
            )
        rows.append({k: torch.from_numpy(a) for k, a in archive_arrays(path).items()})
    return rows


@torch.no_grad()
def dev_score(model, rows, device):
    scores = []
    for i, row in enumerate(rows):
        z, m, y = [row[k].to(device) for k in ("z", "m", "y")]
        prev = torch.cat([z[:1], z[:-1]]).mean(1)
        rng = generator(device, "dev", i)
        parts = []
        for start in range(0, len(z) - 1, 32):
            ids = slice(start, min(len(z) - 1, start + 32))
            f = z[ids]
            p = model(f, prev[ids], m[ids], z.new_ones(len(f)), normal(f, rng))
            parts.append(crps_parts(p, y[1:][ids])[0].mean((1, 2)))
        scores.append(float(torch.cat(parts).mean()))
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite dev CRPS")
    return scores


def fit(head, train, dev, out, device, epochs=EPOCHS):
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
    records = []
    if (out / "last.pt").is_file():
        records = restore(load(out / "last.pt", device), head, opt)["records"]
    for epoch in range(len(records), epochs):
        start = tick(device)
        head.train()
        losses = []
        rng = generator(device, "prior", epoch)
        for ix in torch.randperm(
            len(train["h"]), generator=generator("cpu", "order", epoch)
        ).split(24):
            z, prev, m, h, y = [
                train[key][ix].to(device) for key in ("z", "prev", "m", "h", "y")
            ]
            opt.zero_grad(set_to_none=True)
            loss = head.loss(
                z,
                prev,
                m,
                h,
                normal(z, rng),
                y,
                torch.rand(len(z), generator=rng, device=device),
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite CFM")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(float(loss.detach()))
        end = tick(device)
        scores = dev_score(head.eval(), dev, device)
        row = dict(
            epoch=epoch + 1,
            loss=float(np.mean(losses)),
            crps=float(np.mean(scores)),
            train_s=end - start,
            dev_s=tick(device) - end,
        )
        save(out / f"epoch-{epoch+1}.pt", dict(model=head.state_dict()))
        row["sha"] = sha256(out / f"epoch-{epoch+1}.pt")
        records.append(row)
        save(out / "last.pt", checkpoint(head, opt, dict(records=records)))
        atomic_json(out / "curve.json", records)
        print("P6_DEV", row, flush=True)
    atomic_json(out / "curve.json", records)
    chosen = min(records, key=lambda a: a["crps"])
    pick = out / ("epoch-%d.pt" % chosen["epoch"])
    if sha256(pick) != chosen["sha"]:
        raise ValueError("Selected predictor changed")
    atomic_json(out / "selected.json", chosen)
    head.load_state_dict(load(pick, device)["model"])
    return head.eval()


def main(out, data):
    root, base, c, v = locked(out, data)
    train, dev, held = split(c, v)
    device = configure(False, 3)
    models = frozen(base, device)
    record = dict(
        initialization_seed=20261016,
        torch_version=str(torch.__version__),
        teacher=TEACHER,
        val=VAL,
        weights=WEIGHTS,
        train=train,
        development=dev,
        evaluation=held,
        intervention=held[:PILOT],
        horizons=list(HORIZONS),
        epochs=EPOCHS,
        seed=4071,
        gpu=environment(device)["gpu"],
        revision=(out / "revision.txt").read_text().strip(),
    )
    bind(out, record)
    print(
        "PREDICT_LOCKED",
        device,
        record["gpu"],
        len(train),
        len(dev),
        len(held),
        flush=True,
    )
    start = tick(device)
    a = cache(models["f0"], root, c, data, train, out, device)
    b = development(models["f0"], root, v, data, dev, out, device)
    print("TRAIN_READY", len(a["h"]), len(b), flush=True)
    head = fit(FutureFlow().to(device), a, b, out, device)
    del a, b
    run = digest([record, read_json(out / "selected.json")])
    for i, n in enumerate(held):
        file = out / "evaluation" / (n + ".json")
        trace = out / "trace" / (n + ".npz")
        if file.exists():
            if (
                not committed(trace)
                or read_json(file)["run"] != run
                or read_json(file)["sha"] != sha256(trace)
            ):
                raise ValueError("Mixed evaluation traces")
            continue
        begin = tick(device)
        x, init = tensors(source(root, v, data, n, True), device)
        row, arrays = evaluate(models, head, x, init, n, i < PILOT)
        commit_array(trace, arrays, case=n)
        row.update(
            run=run,
            sha=sha256(trace),
            wall_s=tick(device) - begin,
            peak_bytes=peak(device),
        )
        atomic_json(file, row)
        print("P1_P7", i + 1, len(held), n, row["wall_s"], flush=True)
    atomic_json(
        out / "evaluated.json",
        dict(
            run=run,
            cases=len(held),
            last_segment_s=tick(device) - start,
            peak_bytes=peak(device),
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
