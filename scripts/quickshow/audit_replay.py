"""Lock a random audit subset before a two-fidelity policy screen.

Plan before any scores are read. Compare ONLY frozen acquisition trajectories
when using a common back end. The point estimate targets the finite pool of
videos, masks and noise keys. Never select a final model from this output.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np
from paired_estimator import draw, estimate, SEED

METRICS = ("psnr", "ssim", "mae", "unobserved_mae")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return Path(path).read_text(encoding="utf-8-sig")


def js(path):
    return json.loads(read_json(path))


def write_new(path, data):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def plan(folder, count=64, n=16, seed=SEED, arms=("f0", "score")):
    if (not 2 <= n <= count <= 160 or len(set(arms)) != len(arms)
            or len(arms) < 2 or not {"f0", "score"}.issubset(arms)
            or any(not re.fullmatch("[a-zA-Z0-9_-]+", k) for k in arms)):
        raise ValueError("count, n or arm error")
    idx = draw(count, n, seed).tolist()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    indices = folder / "indices.json"
    write_new(indices, idx)
    lock = dict(count=count, n=n, seed=seed, beta=1.0, fast=16, target=50,
                arms=list(arms), indices_sha=sha(indices))
    write_new(folder / "plan.json", lock)
    return lock


def check(folder):
    """Verify cluster receipts or the hash-checked local export."""
    folder = Path(folder)
    if (folder / "analysis_receipt.json").exists():
        r = js(folder / "analysis_receipt.json")
        members, archive = r["members"], r["sha256"]
    else:
        r = js(folder / "verified.json")
        members, archive = r["files"], r["archive"]
    if sha(folder / "analysis.tar.gz") != archive:
        raise ValueError("archive digest mismatch")
    for name in ("model_run.json", "cases.csv", "runtime.json", "revision.txt"):
        if name not in members or sha(folder / name) != members[name]:
            raise ValueError(f"artifact digest mismatch for {name}")
    model = js(folder / "model_run.json")
    if read_json(folder / "revision.txt").strip() != model["revision"]:
        raise ValueError("runtime revision mismatch")
    runtime = js(folder / "runtime.json")
    with (folder / "cases.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return model, runtime, rows, archive


def grid(rows, cases, arms, steps):
    ix = {(int(r["case"]), r["arm"], int(r["steps"])): r for r in rows}
    if (len(rows) != len(ix)
            or set(ix) != set(itertools.product(cases, arms, [steps]))):
        raise ValueError("missing, duplicate or wrong cohort")
    if any(len({ix[i, a, steps]["frames"] for a in arms}) != 1 for i in cases):
        raise ValueError("lengths differ between arms")
    if any(not 2 <= int(r["frames"]) <= 64 or
           not re.fullmatch(r"[a-f0-9]{16}", r["mask_hash"]) or
           not np.isfinite([float(r[k]) for k in METRICS]).all() for r in rows):
        raise ValueError("invalid metrics or masks")
    return ix


def compare(folder, fast, audit):
    folder = Path(folder)
    pre, path = js(folder / "plan.json"), folder / "indices.json"
    idx = js(path)
    n, count, arms = pre["n"], pre["count"], pre["arms"]
    if (pre["beta"] != 1.0 or pre["fast"] != 16 or pre["target"] != 50
            or pre["indices_sha"] != sha(path) or len(idx) != n
            or any(type(i) is not int for i in idx)
            or draw(count, n, pre["seed"]).tolist() != idx):
        raise ValueError("plan changed")
    v, u, lo, h1 = check(fast)
    w, t, hi, h2 = check(audit)
    for key in ("cohort", "revision", "arms", "count", "order", "warm_start"):
        if v[key] != w[key]:
            raise ValueError(f"mismatch on {key}")
    if (v["arms"] != arms or v["count"] != count or v["warm_start"] != 450
            or "indices" in v or w.get("indices") != idx
            or w.get("indices_sha") != sha(path) or v["steps"] != [16]
            or w["steps"] != [50] or u["identities"] != t["identities"]
            or set(t["identities"]) != set(arms)):
        raise ValueError("inputs differ from planned comparison")
    devices = {a["device"] for entry in (u, t) for a in entry.get("loads", {}).values()}
    if len(devices) > 1:
        raise ValueError("backend device pairing failed")
    a = grid(lo, range(count), arms, 16)
    b = grid(hi, idx, arms, 50)
    for i, j in itertools.product(idx, arms):
        for k in ("frames", "mask_hash"):
            if a[i, j, 16][k] != b[i, j, 50][k]:
                raise ValueError("different measurement trajectories")
    out = []
    for base, arm in itertools.combinations(arms, 2):
        for k in METRICS:
            def delta(arr, indices, steps):
                return np.array([float(arr[i, arm, steps][k]) - float(arr[i, base, steps][k])
                                 for i in indices])
            x, y = delta(a, range(count), 16), delta(b, idx, 50)
            est = estimate(x, y, idx, beta=1.0)
            out.append(dict(arm=arm, ref=base, metric=k, positive_is_better=not k.endswith("mae"),
                            fast_mean=float(x.mean()), sampled_50=float(y.mean()),
                            shift=float(np.mean(y - x[idx])), estimated_50=float(est["estimate"]),
                            se=float(est["se_finite_pool"]), se_simple=float(est["se_simple"])))
    return dict(plan=pre, revision=v["revision"], cohort=v["cohort"],
                device=sorted(devices), archives=[h1, h2], rows=out,
                scope="Sample estimate for this finite pool only, not a full 50-step replay. "
                      "MAEs are candidate minus reference on own support. "
                      "Reuse the two CASL reference arms on the same type of GPU. "
                      "Check the actual submit logs if device metadata is unavailable.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    c = sub.add_parser("plan")
    c.add_argument("out", type=Path)
    c.add_argument("--seed", type=int, default=SEED)
    c.add_argument("--count", type=int, default=64)
    c.add_argument("--n", type=int, default=16)
    c.add_argument("--arms", nargs="+", default=["f0", "score"])
    d = sub.add_parser("compare")
    d.add_argument("plan", type=Path)
    d.add_argument("fast", type=Path)
    d.add_argument("audit", type=Path)
    d.add_argument("--output", type=Path)
    x = parser.parse_args()
    if x.action == "plan":
        result = plan(x.out, x.count, x.n, x.seed, x.arms)
    else:
        result = compare(x.plan, x.fast, x.audit)
        if x.output:
            write_new(x.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
