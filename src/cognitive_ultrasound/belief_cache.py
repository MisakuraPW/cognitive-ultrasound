"""M1--3. Fit on the first 896 locked train videos, hold out the last 128."""

import csv
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import correlate1d
from .preparation.common import atomic_json, atomic_npz, read_json, digest
from .student_protocol import verified_teacher, read_case
from .provenance import sha256

TEACHER = "600c0fcc229229bd1b4676625cf41a3515e68813994d982da49fdfa6341cc868"
RADII = (1, 2, 4, 8)
LAGS = (1, 2, 4, 8, 16)
FIELDS = ("mean", "spread", "score", "dmean", "dspread", "dscore")


def fields(a):
    p = a["posterior"]
    base = [p.mean(1), abs(p[:, 0] - p[:, 1]) / 2, a["raw_scores"]]
    return dict(zip(FIELDS, base + [np.diff(x, axis=0) for x in base]))


def transport(p, lag):
    # Exact quadratic optimal transport between two equally weighted two-point sets.
    a, b = p[:-lag], p[lag:]
    dist = lambda y: np.square(a - y).mean((1, 2, 3))
    return np.sqrt(np.minimum(dist(b), dist(b[:, ::-1]))).mean()


def design(a, mu):
    mask = a["mask"][1:]
    y = np.zeros_like(mu[1:])
    y.swapaxes(1, 2)[mask] = a["measurements"][1:].reshape(-1, 112)
    return mask[:, None], y


def normals(innovation, delta):
    # Sufficient statistics in depth-preserving angle neighborhoods.
    r = max(RADII)
    pad = np.pad(innovation, ((0, 0), (0, 0), (r, r)))
    design = np.lib.stride_tricks.sliding_window_view(pad, 2 * r + 1, axis=-1)
    g = np.zeros((2 * r + 1, 2 * r + 1))
    v = np.zeros(2 * r + 1)
    for i in range(0, len(delta), 16):
        x = np.ascontiguousarray(design[i : i + 16].reshape(-1, len(v)))
        g += x.T @ x
        v += x.T @ delta[i : i + 16].ravel()
    return g, v


def kernels(g, v):
    result = {"hold": np.zeros(1), "overwrite": np.ones(1)}
    for r in RADII:
        idx = slice(max(RADII) - r, max(RADII) + r + 1)
        result[f"k{2*r+1}"] = np.linalg.solve(
            g[idx, idx] + np.eye(2 * r + 1) * 1e-5, v[idx]
        )
    return result


def rollout(mu, mask, y, w):
    one = mu[:-1] + correlate1d((y - mu[:-1]) * mask, w, axis=-1, mode="constant")
    state = mu[0]
    series = []
    for m, z in zip(mask, y):
        state = state + correlate1d((z - state) * m, w, axis=-1, mode="constant")
        series.append(state)
    return one, np.stack(series)


def describe(a, fit):
    x = fields(a)
    mu = x["mean"]
    mask, y = design(a, mu)
    row = {"frames": len(mu)}
    for key, data in x.items():
        z = data.reshape(len(data), -1)
        z = z - z.mean(0)
        gram = z @ z.T
        ev = np.maximum(0, np.linalg.eigvalsh(gram).astype(float))
        ev = ev[ev > 0] / max(ev.sum(), 1e-18)
        row[key + "_pc5"] = ev[-5:].sum()
        row[key + "_rank"] = np.exp(-ev @ np.log(ev))
        for lag in LAGS:
            if len(z) > lag:
                l, r = z[:-lag], z[lag:]
                row[f"{key}_corr{lag}"] = (l * r).sum() / max(
                    np.sqrt((l * l).sum() * (r * r).sum()), 1e-18
                )
        if fit is not None:
            row[key + "_transfer5"] = np.square(z @ fit[key].T).sum() / max(
                np.trace(gram), 1e-18
            )
    for lag in LAGS:
        if len(mu) > lag:
            row[f"w2_{lag}"] = transport(a["posterior"], lag)
    if fit is None:
        g, v = normals((y - mu[:-1]) * mask, x["dmean"])
        sketches = {k: (t[len(t) // 2] - t.mean(0)).ravel() for k, t in x.items()}
        return row, dict(g=g, v=v, **sketches)
    for name, w in kernels(fit["g"], fit["v"]).items():
        for mode, pred in zip(("step", "recursive"), rollout(mu, mask, y, w)):
            e = (mu[1:] - pred) ** 2
            if not np.isfinite(e).all():
                raise FloatingPointError(f"unstable {name}")
            row[f"{mode}_{name}_all"] = e.mean()
            row[f"{mode}_{name}_free"] = (e * (~mask)).mean() * 112 / 98
            row[f"{mode}_{name}_late"] = e[-min(16, len(e)) :].mean()
    return row, None


def basis(draws):
    # Leading right singular vectors, using the much smaller case Gram matrix.
    h = np.stack(draws).astype(np.float64)
    ev, u = np.linalg.eigh(h @ h.T)
    return ((u[:, -5:].T @ h) / np.sqrt(np.maximum(ev[-5:, None], 1e-12))).astype("f")


def table(out, rows):
    with (out / "cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def report(out, rows, fit):
    import matplotlib.pyplot as plt

    table(out, rows)
    val = rows[896:]
    avg = lambda key: float(np.mean([r[key] for r in val if key in r]))
    weights = kernels(fit["g"], fit["v"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    a, b, c, d = axes.flat
    idx = np.arange(6)
    for offset, label, key, color in [
        (-0.19, "Within video", "pc5", "#126873"),
        (0.19, "Transferred", "transfer5", "#DC7633"),
    ]:
        a.bar(
            idx + offset,
            [avg(k + "_" + key) for k in FIELDS],
            0.38,
            label=label,
            color=color,
        )
    a.set(
        xticks=idx,
        xticklabels=FIELDS,
        ylabel="Variance fraction",
        title="A   Five principal components",
    )
    a.legend(frameon=False)
    for key in FIELDS[:3]:
        b.plot(LAGS, [avg(f"{key}_corr{i}") for i in LAGS], "o-", label=key)
    b.set(
        xlabel="Lag (frames)",
        ylabel="Centered correlation",
        title="B   Temporal structure",
    )
    b.legend(frameon=False)
    c.plot(LAGS, [avg(f"w2_{l}") for l in LAGS], "o-", color="#126873")
    c.set(
        xlabel="Lag (frames)",
        ylabel="RMS distance",
        title="C   Optimal two-particle matching",
    )
    md = [
        "# CASL 教师信念变化",
        "训练折前 896 例拟合，后 128 例仅评估。逐例等权。分歧取双粒子总体标准差，d 表示逐帧差。跨例基底来自拟合集每例去时均的中间帧，留出例去本例时均后投影。各时距先匹配两个无序粒子，再取每像素均方根距离。",
        "![诊断图](evidence.png)",
        "|核宽|一步全图改善|一步未测改善|递推全图改善|递推未测改善|末16帧递推改善|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    gains = {}
    for key in weights:
        gains[key] = [
            np.mean(
                [
                    1 - r[f"{mode}_{key}_{reg}"] / max(r[f"{mode}_hold_{reg}"], 1e-15)
                    for r in val
                ]
            )
            for mode, reg in (
                ("step", "all"),
                ("step", "free"),
                ("recursive", "all"),
                ("recursive", "free"),
                ("recursive", "late"),
            )
        ]
        md.append("|" + key + "|" + "|".join(f"{x:.2%}" for x in gains[key]) + "|")
    for i, label in [(1, "Single update"), (3, "Recursive")]:
        d.plot(list(weights), [100 * x[i] for x in gains.values()], "o-", label=label)
    d.set(
        ylabel="Unmeasured MSE reduction (%)",
        title="D   Versus carrying the last state",
    )
    d.legend(frameon=False)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"evidence.{ext}", dpi=200)
    plt.close(fig)
    md += [
        "",
        "收益以同例不更新为分母，一步使用上一时刻教师均值，递推只从首帧开始并沿固定测量更新。评价目标为教师均值，不能直接推断临床质量、自主选线收益或全局低秩。原始量见 cases.csv，基底和正规方程见 fit.npz。",
    ]
    (out / "report.md").write_text(
        "\n\n".join(md[:3]) + "\n\n" + "\n".join(md[3:]), encoding="utf8"
    )
    atomic_json(
        out / "complete.json",
        dict(
            teacher=TEACHER,
            cases=len(rows),
            frames=sum(r["frames"] for r in rows),
            kernels=weights,
            gains=gains,
            files={
                p: sha256(out / p)
                for p in (
                    "cases.csv",
                    "fit.npz",
                    "report.md",
                    "evidence.pdf",
                    "evidence.png",
                )
            },
        ),
    )


def main(out, data):
    root = out.parent / "flow-student-1024-teacher-1937651"
    contract = verified_teacher(root)
    if digest(contract) != TEACHER:
        raise ValueError("Wrong teacher")
    rows = []
    fit = None
    for i, name in enumerate(contract["groups"]["train"]):
        if i == 896:
            paths = [out / "fit" / (str(j) + ".npz") for j in range(i)]
            fit = {}
            for key in ("g", "v", *FIELDS):
                values = []
                for p in paths:
                    with np.load(p) as z:
                        values.append(z[key])
                fit[key] = sum(values) if key in ("g", "v") else basis(values)
            atomic_npz(out / "fit.npz", **fit)
        path = out / "cases" / (name + ".json")
        if not path.exists():
            a = read_case(root, contract, data, "train", name)
            row, sketch = describe(a, fit)
            if sketch is not None:
                atomic_npz(out / "fit" / (str(i) + ".npz"), **sketch)
            atomic_json(
                path, dict(case=name, role="fit" if fit is None else "holdout", **row)
            )
        rows.append(read_json(path))
        if i % 16 == 0:
            print("M1-M3", i + 1, name, flush=True)
    report(out, rows, fit)
    print("BELIEF_CACHE_OK")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
