"""Train-fold-only signal audit. The stored score is an independent channel."""

import sys
from pathlib import Path
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import correlate1d
from scipy.stats import rankdata
from .belief_cache import TEACHER, FIELDS, fields, design, kernels
from .student_protocol import read_case, verified_teacher, report_bundle
from .preparation.common import read_json, atomic_json, atomic_npz, digest
from .predict_report import interval, table
from .provenance import sha256

OLD = "belief-cache-803c6c39578499bb311e264fb78ffe66eec5abb7"
FIT = "332fb8178862bc6cc75bc5f343d50182cbcb07412236ec5192ff6d31e908dd55"


def select(scores):
    s = scores.copy()
    a = np.zeros(s.shape, bool)
    for _ in range(14):
        i = np.where(a, -np.inf, s).argmax(1)
        a[np.arange(len(a)), i] = True
        d = (np.arange(s.shape[-1]) - i[:, None]) ** 2
        s *= np.where(d <= 4, -np.expm1(-0.5 * d), 1)
    return a


def sketch(a):
    x = fields(a)
    m = a["mask"][1:].astype(float)
    pad = np.pad(m, ((0, 0), (4, 4)))
    b = np.lib.stride_tricks.sliding_window_view(pad, 9, axis=-1).reshape(-1, 9)
    return {
        **{k: z.mean(0, dtype=float) for k, z in x.items()},
        "g": b.T @ b,
        "v": b.T @ x["dmean"].mean(1).ravel(),
    }


def compress(x, center, basis):
    z = x - center
    yield "static", 0, np.broadcast_to(center, x.shape)
    r = z.reshape(len(x), -1)
    yield "pc5", 5, center + ((r @ basis.T) @ basis).reshape(z.shape)
    axes = tuple(range(1, z.ndim))
    spec = dctn(z, axes=axes, norm="ortho")
    for k in (4, 14, 28, 56):
        sl = (slice(None),) + (slice(k),) * len(axes)
        keep = np.zeros_like(spec)
        keep[sl] = spec[sl]
        yield "dct" + str(k), k ** len(axes), center + idctn(
            keep, axes=axes, norm="ortho"
        )
    yield "raw", r.shape[1], x


def rank(x, y):
    def unit(a):
        v = rankdata(a, axis=1)
        v -= v.mean(1, keepdims=True)
        return v / np.maximum(1.0e-10, np.linalg.norm(v, axis=1, keepdims=True))

    return (unit(x) * unit(y)).sum(1).mean()


def fidelity(a, x, center, fit):
    rows = []
    for k, z in x.items():
        inc = k.startswith("d")
        start = int(inc)
        diff = z - center[k]
        power = np.square(diff).sum(dtype=float)
        motion = np.square(np.diff(z, axis=0)).sum(dtype=float)
        for mode, size, u in compress(z, center[k], fit[k]):
            err = u - z
            row = dict(
                group=k + "/" + mode,
                dim=size,
                energy=1 - np.square(err).sum(dtype=float) / max(power, 1.0e-15),
                motion=1
                - np.square(np.diff(err, axis=0)).sum(dtype=float)
                / max(motion, 1.0e-15),
            )
            if z.ndim == 3:
                row["free_mae"] = abs(err).mean(1)[~a["mask"][start:]].mean()
            else:
                scores = u + x["score"][:-1] if inc else u
                # No action after the last frame; compare only actually executed masks.
                chosen = select(scores[:-1])
                row.update(
                    rho=rank(scores[:-1], x["score"][start:-1]),
                    match=(chosen & a["mask"][1 + start :]).sum(1).mean(),
                    exact=(chosen == a["mask"][1 + start :]).all(1).mean(),
                )
            rows.append(row)
    return rows


def effects(a, x, w, mask_w, seed):
    m, y = design(a, x["mean"])
    e = (y - x["mean"][:-1]) * m
    rng = np.random.default_rng(seed)
    fake = e.copy()
    for t, active in enumerate(m[:, 0]):
        ids = np.flatnonzero(active)
        fake[t][:, ids] = e[t][:, rng.permutation(ids)]
    distance = np.abs(np.arange(112)[:, None] - np.arange(112))
    dist = np.stack([distance[:, s].min(1) for s in m[:, 0]])
    age = np.zeros_like(dist)
    age[0] = 1
    for t in range(1, len(age)):
        age[t] = np.where(m[t - 1, 0], 1, age[t - 1] + 1)
    # Time since prior measurement, capped by the observable prefix.
    change = np.abs(x["dmean"]).mean((1, 2))
    phase = np.arange(len(m)) * 3 // len(m)
    groups = {
        "all": dist >= 0,
        "measured": dist == 0,
        "near": (dist > 0) & (dist <= 2),
        "far": dist > 2,
    }
    for lo, hi in [(0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 112)]:
        groups[f"distance{lo}"] = (dist >= lo) & (dist <= hi)
    for i in range(3):
        groups["phase" + str(i)] = np.broadcast_to((phase == i)[:, None], dist.shape)
        groups["motion" + str(i)] = np.broadcast_to(
            (np.searchsorted(np.quantile(change, [1 / 3, 2 / 3]), change) == i)[
                :, None
            ],
            dist.shape,
        )
        groups["age" + str(i)] = np.digitize(age, [3, 9]) == i

    def filt(z, k):
        return correlate1d(z, k, axis=-1, mode="constant")

    result = []
    base = np.square(x["dmean"]).mean(1)
    for key, pred in (
        ("hold", 0),
        ("mask", filt(m.astype("f"), mask_w)),
        ("permuted", filt(fake, w)),
        ("innovation", filt(e, w)),
    ):
        loss = np.square(x["dmean"] - pred).mean(1)
        for group, j in groups.items():
            if j.any():
                result.append(
                    dict(
                        group=group + "/" + key,
                        count=int(j.sum()),
                        mse=loss[j].mean(),
                        reduction=1 - loss[j].sum() / max(base[j].sum(), 1.0e-15),
                    )
                )
    return result


def summarize(rows):
    stats = {}
    for row in rows:
        g = stats.setdefault(row["group"], {})
        for k, v in row.items():
            if k not in {"case", "group"}:
                g.setdefault(k, []).append(v)
    return {g: {k: interval(x) for k, x in d.items()} for g, d in stats.items()}


def main(out, data):
    root = out.parent / "flow-student-1024-teacher-1937651"
    contract = verified_teacher(root)
    fitfile = out.parent / OLD / "fit.npz"
    names = contract["groups"]["train"]
    if digest(contract) != TEACHER or sha256(fitfile) != FIT or len(set(names)) != 1024:
        raise ValueError("source lock")
    with np.load(fitfile) as f:
        fit = dict(f)
    w = kernels(fit["g"], fit["v"])["k9"]
    center = {}
    for i, n in enumerate(names[:896]):
        path = out / "means" / (n + ".npz")
        if not path.exists():
            atomic_npz(path, **sketch(read_case(root, contract, data, "train", n)))
        with np.load(path) as s:
            for k in s.files:
                center[k] = center.get(k, 0) + s[k] / 896
        if i % 32 == 0:
            print("fit", i + 1, n, flush=True)
    wm = np.linalg.solve(center["g"] + np.eye(9) * 1.0e-6, center["v"])
    center = {k: center[k].astype("f") for k in FIELDS}
    rows = []
    for i, n in enumerate(names[896:]):
        path = out / "diagnostics" / (n + ".json")
        if not path.exists():
            a = read_case(root, contract, data, "train", n)
            x = fields(a)
            r = fidelity(a, x, center, fit) + effects(a, x, w, wm, 407 + i)
            atomic_json(
                path,
                [
                    dict(
                        case=n,
                        **{
                            k: float(v) if isinstance(v, np.generic) else v
                            for k, v in item.items()
                        },
                    )
                    for item in r
                ],
            )
        rows += read_json(path)
        print("diagnostic", i + 1, n, flush=True)
    table(out / "cases.csv", rows)
    summary = summarize(rows)
    atomic_json(out / "summary.json", summary)
    atomic_json(
        out / "source.json",
        dict(
            teacher=TEACHER,
            fit=FIT,
            train=names[:896],
            diagnostic=names[896:],
            kernel=w.tolist(),
            mask=wm.tolist(),
            revision=out.name,
            spread="absolute pair difference / 2",
            action="executed next mask; from stored scores only",
        ),
    )
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    modes = ["static", "pc5", "dct4", "dct14", "dct28", "dct56", "raw"]
    for ax, measure, keys in zip(
        axes,
        ["energy", "free_mae", "match"],
        [FIELDS, FIELDS[:2] + FIELDS[3:5], ("score", "dscore")],
    ):
        for k in keys:
            ax.plot(
                modes,
                [summary[k + "/" + v][measure]["mean"] for v in modes],
                ".-",
                label=k,
            )
        ax.tick_params(axis="x", rotation=45)
        ax.set_title(measure)
        ax.legend(fontsize=8)
    fig.savefig(out / "compression.png", dpi=155)
    report_bundle(out, ["cases.csv", "summary.json", "compression.png", "source.json"])
    atomic_json(out / "complete.json", read_json(out / "analysis_receipt.json"))
    print("EVOLUTION_OK")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
