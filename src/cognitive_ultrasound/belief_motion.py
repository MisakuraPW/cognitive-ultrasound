"""Retrospective descriptive dynamics on unmodified teacher sequences."""

import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import correlate1d, maximum_filter1d
from .student_protocol import read_case, verified_teacher, report_bundle, frames_for
from .belief_cache import fields, kernels, TEACHER
from .belief_evolution import OLD, FIT
from .preparation.common import atomic_json, read_json, digest, atomic_npz
from .predict_report import interval, table
from .provenance import sha256

LAGS = (1, 2, 4, 8, 12, 16, 24)


def dot(x, y):
    return float(np.einsum("ij,ij->", x, y, dtype=np.float64))


def norm(x):
    return np.sqrt(max(0, dot(x, x)))


def cosine(x, y):
    return dot(x, y) / max(norm(x) * norm(y), 1e-16)


def center(x):
    return x - x.mean(0)


def basis(x):
    z = center(x)
    _, u = np.linalg.eigh(z @ z.T)
    b = u[:, -2:][:, ::-1].T @ z
    if np.linalg.matrix_rank(b) < 2:
        raise ValueError("degenerate axis fit")
    return np.linalg.qr(b.T)[0]


def coords(fit, x, m, missing):
    b = basis(fit)
    xx = center(x)
    mm = center(m)
    p = xx @ b
    q = mm @ b
    # Remove the static image before masking to avoid mask-induced flicker.
    r = center((xx * missing) @ b)
    s = center((mm * missing) @ b)
    rows = []
    for k in range(2):
        a = p[:, k : k + 1]
        d = q[:, k : k + 1]
        rows.append(
            dict(
                axis=k + 1,
                corr=cosine(a, d),
                ratio=norm(d) / max(norm(a), 1e-15),
                ex=dot(a, a) / max(dot(xx, xx), 1e-16),
                em=dot(d, d) / max(dot(mm, mm), 1e-16),
                unseen=cosine(r[:, k : k + 1], s[:, k : k + 1]),
                unseen_ratio=norm(s[:, k : k + 1]) / max(norm(r[:, k : k + 1]), 1e-15),
            )
        )
    return b, rows


def accum(x, h):
    # prefix sums impose the same start/end weights on one-step energies.
    dx = np.diff(x, axis=0)
    g = np.r_[0.0, np.cumsum(np.einsum("ij,ij->i", dx, dx))]
    d = x[h:] - x[:-h]
    return dot(d, d) / max((g[h:] - g[:-h]).sum(), 1e-16)


def bridge(x, m, s, q, b, h):
    p = m @ b
    r = x @ b
    d = m[h:] - m[:-h]
    u = x[h:] - x[:-h]
    dp = p[h:] - p[:-h]
    du = r[h:] - r[:-h]

    def corr(z):
        z = center(z)
        return cosine(z[h:], z[:-h])

    return dict(
        h=h,
        windows=len(d),
        cp=accum(p, h),
        co=accum(m - p @ b.T, h),
        cxp=accum(r, h),
        cxo=accum(x - r @ b.T, h),
        cs=accum(s, h),
        cq=accum(q, h),
        cm=accum(m, h),
        cx=accum(x, h),
        ce=accum(m - x, h),
        cos=cosine(d, u),
        cos_p=cosine(dp, du),
        cos_o=cosine(d - dp @ b.T, u - du @ b.T),
        share=dot(dp, dp) / max(dot(d, d), 1e-16),
        share_x=dot(du, du) / max(dot(u, u), 1e-16),
        rm=corr(m),
        rx=corr(x),
        rs=corr(s),
        rq=corr(q),
        re=corr(m - x),
    )


def split_gain(y, a, b):
    den = max(dot(y, y), 1e-16)
    v = 2 * y - a - b
    old = dot(a, v) / den
    new = dot(b, v) / den
    e = y - a - b
    gain = 1 - dot(e, e) / den
    if abs(gain - old - new) > 1e-7:
        raise ArithmeticError("decomposition")
    return dict(total=gain, old=old, new=new)


def decompose(x, m, mask, w, b):
    def spread(z):
        return correlate1d(z * mask[1:, None], w, axis=-1, mode="constant").reshape(
            len(z), -1
        )

    old = spread(x[:-1] - m[:-1])
    new = spread(x[1:] - x[:-1])
    if not np.allclose(old + new, spread(x[1:] - m[:-1]), atol=1e-7):
        raise ValueError("innovation")

    def sums(z):
        pre = np.vstack([np.zeros((1, z.shape[1])), z.cumsum(0)])
        return pre

    pa, pb = sums(old), sums(new)
    rows = []
    for h in (1, 4, 8, 12):
        if h >= len(x):
            continue
        values = [
            (m[h:] - m[:-h]).reshape(len(m) - h, -1),
            pa[h:] - pa[:-h],
            pb[h:] - pb[:-h],
        ]
        proj = [z @ b for z in values]
        for group, v in [
            ("all", values),
            ("plane", proj),
            ("orth", [z - u @ b.T for z, u in zip(values, proj)]),
            (
                "free_end",
                [
                    (z.reshape(-1, 112, 112) * ~mask[h:, None]).reshape(z.shape)
                    for z in values
                ],
            ),
        ]:
            rows.append(dict(h=h, region=group, **split_gain(*v)))
    return rows


def clocks(m, s, x, q, mask):
    error = abs(m - x).mean(1)
    spread = s.mean(1)
    result = []
    for kind, seen in (
        ("own", mask),
        (
            "radius1",
            maximum_filter1d(mask.astype(np.int8), 3, axis=1, mode="constant").astype(
                bool
            ),
        ),
    ):
        t = np.arange(len(m))[:, None]
        last = np.maximum.accumulate(np.where(seen, t, -1), axis=0)
        age = t - last
        for j in (-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16):
            if j < 0:
                take = np.zeros_like(seen)
                take[:j] = seen[-j:]
            else:
                take = (
                    (last >= 0)
                    & (age >= j)
                    & ((age < (j + 1 if j < 8 else j + 4)) if j < 16 else True)
                )
            if take.any():
                result.append(
                    dict(
                        clock=kind,
                        age=j,
                        count=int(take.sum()),
                        error=error[take].mean(),
                        spread=spread[take].mean(),
                        score=q[take].mean(),
                    )
                )
    return result


def analyze(x, a, w):
    if not np.array_equal(
        x.swapaxes(1, 2)[a["mask"]].reshape(len(x), 14, 112), a["measurements"]
    ):
        raise ValueError("alignment")
    f = fields(a)
    mask = a["mask"]
    q = f["score"].astype(float)
    m, s, x = [v.astype(float) for v in (f["mean"], f["spread"], x)]
    if not all(np.isfinite(y).all() for y in (m, s, x, q)):
        raise ValueError("nonfinite")
    cut = len(x) // 2
    X, M, S = [y.reshape(len(y), -1) for y in (x, m, s)]
    missing = np.broadcast_to(~mask[:, None], x.shape).reshape(len(x), -1)
    axes = []
    series = {}
    for order, tr, ev in [
        ("back_fit", slice(cut, None), slice(None, cut)),
        ("front_fit", slice(None, cut), slice(cut, None)),
    ]:
        for tag, z in [("image", X), ("mean", M)]:
            b, rows = coords(z[tr], X[ev], M[ev], missing[ev])
            axes.extend(dict(fit=tag, order=order, **r) for r in rows)
            if order == "back_fit":
                series[tag + "_x"] = center(X) @ b
                series[tag + "_m"] = center(M) @ b
                if tag == "image":
                    p = b
    curves = [bridge(X[:cut], M[:cut], S[:cut], q[:cut], p, h) for h in LAGS if h < cut]
    err = center(M - X)
    length = next(
        (j for j in range(1, len(x)) if cosine(err[j:], err[:-j]) <= np.exp(-1)), len(x)
    )
    gains = decompose(x[:cut], m[:cut], mask[:cut], w, p)
    ages = clocks(m, s, x, q, mask)
    full = [
        dict(
            h=h,
            cm=accum(M, h),
            cx=accum(X, h),
            ce=accum(M - X, h),
            cs=accum(S, h),
            cq=accum(q, h),
            cos=cosine(M[h:] - M[:-h], X[h:] - X[:-h]),
            rm=cosine(center(M)[h:], center(M)[:-h]),
            rs=cosine(center(S)[h:], center(S)[:-h]),
        )
        for h in LAGS
        if h < len(M)
    ]
    full_gain = [
        r for r in decompose(x, m, mask, w, p) if r["region"] in ("all", "free_end")
    ]
    series.update(
        error=abs(x - m).mean((1, 2)), spread=s.mean((1, 2)), score=q.mean(1), mask=mask
    )
    return (
        dict(
            axis=axes,
            curve=curves,
            full=full,
            full_gain=full_gain,
            gain=gains,
            clock=ages,
            video=[
                dict(
                    frames=len(x),
                    cut=cut,
                    error_length=length,
                    censored=int(length == len(x)),
                )
            ],
        ),
        series,
    )


GROUPS = {
    "axis": ["fit", "order", "axis"],
    "curve": ["h"],
    "full": ["h"],
    "full_gain": ["region", "h"],
    "gain": ["region", "h"],
    "clock": ["clock", "age"],
    "video": [],
}


def summary(records):
    stats = {}
    for group, items in records.items():
        for r in items:
            label = "/".join([group] + [str(r[k]) for k in GROUPS[group]])
            g = stats.setdefault(label, {})
            for k, v in r.items():
                if k not in GROUPS[group] + ["case"]:
                    g.setdefault(k, []).append(v)
    return {
        g: {
            k: dict(
                **interval(v),
                positive=int((np.array(v) > 0).sum()),
                above_one=int((np.array(v) > 1).sum()),
            )
            for k, v in d.items()
        }
        for g, d in stats.items()
    }


def main(out, data):
    root = out.parent / "flow-student-1024-teacher-1937651"
    c = verified_teacher(root)
    fp = out.parent / OLD / "fit.npz"
    if digest(c) != TEACHER or sha256(fp) != FIT:
        raise ValueError("source")
    with np.load(fp) as z:
        w = kernels(z["g"], z["v"])["k9"]
    records = {g: [] for g in GROUPS}
    names = c["groups"]["train"][-128:]
    for i, n in enumerate(names, 897):
        path = out / "cases" / f"{i}.json"
        series = path.with_suffix(".npz")
        if not path.exists():
            a = read_case(root, c, data, "train", n)
            x = frames_for(data, "train", n)[..., 0]
            metrics, traces = analyze(x, a, w)
            atomic_npz(series, **traces)
            atomic_json(path, dict(metrics=metrics, checksum=sha256(series)))
        row = read_json(path)
        if row["checksum"] != sha256(series):
            raise ValueError(i)
        for g in records:
            records[g].extend(dict(case=i, **r) for r in row["metrics"][g])
        print("MOTION", i, row["metrics"]["video"][0]["frames"], flush=True)
    if sum(r["frames"] for r in records["video"]) != 23082:
        raise ValueError("count")
    for g, rows in records.items():
        table(out / (g + ".csv"), rows)
    stat = summary(records)
    atomic_json(out / "summary.json", stat)
    chosen = sorted(
        (r["corr"], r["case"])
        for r in records["axis"]
        if r["fit"] == "image" and r["order"] == "back_fit" and r["axis"] == 1
    )
    examples = []
    for index in (12, 63):
        corr, i = chosen[index]
        path = out / "cases" / f"{i}.npz"
        with np.load(path) as z:
            examples.append(
                dict(
                    case=i,
                    corr=corr,
                    x=z["image_x"][:, 0].round(4).tolist(),
                    m=z["image_m"][:, 0].round(4).tolist(),
                )
            )
    atomic_json(out / "examples.json", examples)
    atomic_json(
        out / "source.json",
        dict(
            teacher=TEACHER,
            fit=FIT,
            order=digest(names),
            revision=out.name,
            kernel=w.tolist(),
        ),
    )
    report_bundle(
        out,
        ["examples.json", "summary.json", "source.json"]
        + [k + ".csv" for k in records]
        + [f"cases/{i}.npz" for i in range(897, 1025)],
    )
    atomic_json(out / "complete.json", read_json(out / "analysis_receipt.json"))
    print("MOTION_OK")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
