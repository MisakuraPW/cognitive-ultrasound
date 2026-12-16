"""Case-stratified analyses, never pool four branches as independent patients."""

from pathlib import Path
import sys
import numpy as np
from .predict_report import table, interval
from .student_protocol import report_bundle, committed
from .preparation.common import atomic_json, read_json
from .provenance import sha256


def aggregate(rows):
    stats = {}
    for g in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == g]
        if len(set(r["case"] for r in subset)) != len(subset):
            raise ValueError(g)
        stats[g] = {}
        for k in subset[0]:
            if k in ("group", "case"):
                continue
            v = [r[k] for r in subset if k in r]
            stats[g][k] = dict(
                **interval(v),
                p05=float(np.quantile(v, 0.05)),
                p95=float(np.quantile(v, 0.95)),
                positive=int((np.asarray(v) > 0).sum())
            )
    return stats


def paired_cases(name, rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    out = []
    for g, vals in groups.items():
        if len(vals) != 4 or [x["t"] for x in vals] != [x["t"] for x in groups["f0"]]:
            raise ValueError(name)
        row = {
            k: float(np.mean([r[k] for r in vals]))
            for k in vals[0]
            if k not in ("group", "t", "columns", "seed")
        }
        for base in ["f0", "casl"]:
            for metric in ["psnr", "ssim", "mae"]:
                row[metric + "_minus_" + base] = row[metric] - float(
                    np.mean([r[metric] for r in groups[base]])
                )
        out.append(dict(case=name, group=g, **row))
    return out


def main(out):
    lock = read_json(out / "model_run.json")
    b = []
    c = []
    frames = []
    hours = []
    if len(lock["names"]) != 68 or lock["paired"] != lock["names"][:32]:
        raise ValueError("split")
    for name in lock["names"]:
        trace = out / "traces" / (name + ".npz")
        r = read_json(out / "cases" / (name + ".json"))
        if not committed(trace) or sha256(trace) != r["sha"]:
            raise ValueError(name)
        b.extend(dict(case=name, **x) for x in r["rows"])
        timing = dict(case=name, student_s=r["wall_s"])
        if name in lock["paired"]:
            p = read_json(out / "paired" / (name + ".json"))
            if p["sha"] != r["sha"]:
                raise ValueError(name)
            c.extend(paired_cases(name, p["rows"]))
            frames.extend(dict(case=name, **x) for x in p["rows"])
            timing["casl_s"] = p["wall_s"]
        hours.append(timing)
    for label, rows in [
        ("student", b),
        ("pairs", c),
        ("decisions", frames),
        ("timing", hours),
    ]:
        table(out / (label + ".csv"), rows)
    sb = aggregate(b)
    sc = aggregate(c)
    atomic_json(out / "summary.json", dict(student=sb, paired=sc))
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(13, 10), layout="constrained")
    for ax, stats, k, title in [
        (axs[0], sb, "d_crps", "Common unseen CRPS vs F0 (lower is better)"),
        (axs[1], sc, "psnr_minus_casl", "One-step PSNR vs CASL choice (dB)"),
    ]:
        labels = list(stats)
        for i, g in enumerate(labels):
            r = stats[g][k]
            ax.plot(r["ci95"], [i, i], color="#159889")
            ax.scatter(r["mean"], i, color="#213957", s=14)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.axvline(0, color="grey", lw=0.7)
        ax.set_title(title)
    fig.savefig(out / "paired.png", dpi=150)
    report_bundle(
        out,
        [
            "model_run.json",
            "summary.json",
            "student.csv",
            "pairs.csv",
            "decisions.csv",
            "timing.csv",
            "paired.png",
        ],
    )
    atomic_json(out / "complete.json", read_json(out / "analysis_receipt.json"))
    print("EVOLVE_OK", len(b), len(c), len(frames))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
