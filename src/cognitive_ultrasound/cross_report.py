"""One vote per video. Pair targets first, then bootstrap paired case contrasts."""

import sys
from pathlib import Path
import numpy as np
from .cross_lock import setup, jobs, read, artifact, fetch, ARMS, BACK, PRIMARY
from .evolve_metrics import coverage, matches
from .predict_report import table
from .student_protocol import report_bundle
from .speedbench import measurements
from .preparation.common import read_json, atomic_json, digest
from .provenance import sha256

CONTRASTS = {
    "total": {"PP": 1, "II": -1},
    "direct": {"PI": 1, "II": -1},
    "evidence": {"IP": 1, "II": -1},
    "interaction": {"PP": 1, "PI": -1, "IP": -1, "II": 1},
    "direct_on_P": {"PP": 1, "IP": -1},
    "evidence_on_P": {"PP": 1, "PI": -1},
}
RPAIRS = {
    "PP-II": ("PP", "II"),
    "II-official": ("II", "official"),
    "physical-II": ("physical", "II"),
    "physical-official": ("physical", "official"),
}


def gaps(m):
    age = np.zeros(112, int)
    longest = age.copy()
    for mask in m:
        age = np.where(mask, 0, age + 1)
        longest = np.maximum(age, longest)
    return dict(
        longest=int(longest.max()), mean_longest=float(longest.mean()), **coverage(m)
    )


def metric_series(x, arms):
    common = ~np.logical_or.reduce([v["masks"] for v in arms.values()])
    out = {}
    for label, r in arms.items():
        errors = r["images"] - x
        out[label] = []
        for t in range(1, len(x)):
            act = r["masks"][t]
            row = measurements(
                x[t], r["images"][t], np.broadcast_to(act[None, :, None], x[t].shape)
            )
            row.update(
                common_mae=float(abs(errors[t][:, common[t]]).mean()),
                temporal=float(abs(errors[t] - errors[t - 1]).mean()),
                seconds=float(r["step_s"][t - 1]),
            )
            for name, (a, b) in RPAIRS.items():
                if label in (a, b):
                    free = ~(arms[a]["masks"][t] | arms[b]["masks"][t])
                    row["pair_" + name] = float(abs(errors[t][:, free]).mean())
            out[label].append(row)
    return out


def details(out, info, data, n):
    x, cold, source = read(out, data, n, info)
    path = artifact(out, "fm", n)
    fm = fetch(path, source)
    arms = {
        k: fetch(artifact(out, k, n), digest([source, sha256(path), k])) for k in BACK
    }
    if any(not np.array_equal(arms[k]["keys"], arms["II"]["keys"]) for k in BACK):
        raise ValueError(n)
    for k in BACK:
        if k != "official" and not np.array_equal(fm[k], arms[k]["masks"]):
            raise ValueError(k)
    series = {"casl/" + key: rows for key, rows in metric_series(x, arms).items()}
    stats = {}
    timing = dict(
        case=n,
        cold=float(cold["seconds"]),
        fm=read_json(path.with_suffix(".json"))["seconds"],
    )
    for k in BACK:
        timing[k] = read_json(artifact(out, k, n).with_suffix(".json"))["seconds"]
        stats["casl/" + k] = gaps(arms[k]["masks"][1:])
    for k in ARMS:
        m = fm[k][1:]
        prop = fm[k + "_proposal"]
        stats[k] = dict(
            **gaps(m),
            **matches(prop, m),
            overlap_I=matches(m, fm["II"][1:])["exact"],
            multiset=fm[k + "_control"][0],
            score_shift=fm[k + "_control"][1],
            changed_bits=fm[k + "_control"][2],
            global_error=float(fm["global_error"])
        )
        timing["fm_" + k] = float(fm[k + "_seconds"])
        series["fm/" + k] = [
            dict(
                zip(
                    ("mae", "crps", "sd", "paired_mae", "paired_crps", "paired_sd"),
                    values.tolist(),
                )
            )
            for values in fm[k + "_metrics"]
        ]
        stats["fm/" + k] = stats.pop(k)
    return summarize_case(n, series, stats), timing


def summarize_case(n, series, stats):
    rows = []
    frames = []
    for group, items in series.items():
        frames.extend(
            dict(case=n, group=group, t=i + 1, **d) for i, d in enumerate(items)
        )
    length = len(next(iter(series.values())))
    indices = np.arange(length)
    for period, ids in zip(
        ("all", "early", "middle", "late"), [indices, *np.array_split(indices, 3)]
    ):
        if len(ids) == 0:
            continue
        local = {}
        for group, items in series.items():
            if len(items) != length:
                raise ValueError(n)
            local[group] = {
                k: float(np.mean([items[j][k] for j in ids])) for k in items[0]
            }
        for name, coefs in CONTRASTS.items():
            local["effect/" + name] = {
                k: sum(v * local["fm/" + g][k] for g, v in coefs.items())
                for k in ("mae", "crps", "sd")
            }
        for name, (a, b) in RPAIRS.items():
            local["backend/" + name] = {
                k: local["casl/" + a][k] - local["casl/" + b][k]
                for k in (
                    "psnr",
                    "ssim",
                    "mae",
                    "temporal",
                    "common_mae",
                    "pair_" + name,
                )
            }
        for g, d in local.items():
            if period == "all":
                d.update(stats.get(g, {}))
            if not np.isfinite(list(d.values())).all():
                raise ValueError((n, g))
            rows.append(dict(case=n, group=g, period=period, **d))
    return rows, frames


def bootstrap(rows):
    stats = {}
    for r in rows:
        g = stats.setdefault(r["period"] + "/" + r["group"], {})
        for k, v in r.items():
            if k not in ("case", "period", "group"):
                g.setdefault(k, []).append(v)
    samples = {}
    for g, cols in stats.items():
        for k, v in cols.items():
            v = np.array(v, float)
            if len(v) not in samples:
                samples[len(v)] = np.random.default_rng(20261217).integers(
                    len(v), size=(4000, len(v))
                )
            means = v[samples[len(v)]].mean(1)
            cols[k] = dict(
                n=len(v),
                mean=float(v.mean()),
                ci95=np.quantile(means, [0.025, 0.975]).tolist(),
                lower95=float(np.quantile(means, 0.05)),
                positive=int((v > 0).sum()),
                mean_abs=float(abs(v).mean()),
                tails=np.quantile(v, [0.05, 0.95]).tolist(),
            )
    return stats


def main(out, data, phase):
    _, info = setup(out, data)
    rows = []
    frames = []
    time = []
    for n in info["names"][: 2 if phase == "pilot" else 64]:
        (a, b), wall = details(out, info, data, n)
        rows.extend(a)
        frames.extend(b)
        time.append(wall)
        print("CROSS_CHECK", n, len(a), len(b), flush=True)
    summary = bootstrap(rows)
    for name, seq in [("cases", rows), ("frames", frames), ("timing", time)]:
        table(out / (name + ".csv"), seq)
    atomic_json(out / "summary.json", summary)
    lower = summary["all/backend/II-official"]["psnr"]["lower95"]
    receipt = dict(cases=len(time), lower95=lower, margin=-0.1, passes=lower > -0.1)
    if phase == "pilot":
        atomic_json(out / "pilot.json", receipt)
        print("CROSS_PILOT_OK", flush=True)
        return
    files = [
        "model_run.json",
        "cases.csv",
        "frames.csv",
        "summary.json",
        "timing.csv",
        "pilot.json",
        "revision.txt",
    ]
    report_bundle(
        out,
        files
        + [
            p.name
            for p in out.glob("*_*.json")
            if p.name.startswith(("torch_", "cold_", "back_"))
        ],
    )
    atomic_json(
        out / "complete.json",
        dict(**receipt, **read_json(out / "analysis_receipt.json")),
    )
    print("CROSS_OK", receipt, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
