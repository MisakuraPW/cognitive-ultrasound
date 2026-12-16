"""Matched one-step comparisons on an F0 prefix. No autonomous back-end branch persists."""

import sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np
from .belief_lock import locked
from .student_protocol import committed, archive_arrays, frames_for
from .student_full_val import read_case
from .student_casl import teacher_cold
from .hybrid_casl import Official
from .hybrid_contract import sample
from .speedbench import measurements
from .preparation.common import read_json, atomic_json
from .provenance import sha256
from .evolve_metrics import matches, points


def neighbor(mask):
    # Shift right, keeping a contiguous block touching the right edge fixed.
    x = np.flatnonzero(mask)
    ids = np.minimum(x + 1, 112 - len(x) + np.arange(len(x)))
    return np.isin(np.arange(112), ids)


def install(adapter, parent):
    adapter.state = parent
    adapter.state = adapter.clone()


def assess(frame, pred, act, reference, refact):
    mask = np.broadcast_to(act[None, :, None], frame.shape)
    projected = mask & (frame != 0)
    if not np.array_equal(pred[projected], frame[projected]):
        raise ValueError("projection")
    scores = measurements(frame, pred, mask)
    scores["zero_measured"] = int((mask & (frame == 0)).sum())
    common = ~(act | refact)

    def mae(x):
        return float(abs(frame[:, common] - x[:, common]).mean())

    return dict(
        **scores,
        **matches(act[None], refact[None]),
        common_mae=mae(pred),
        common_delta=mae(pred) - mae(reference),
        output_change=float(abs(pred - reference).mean())
    )


def paired(engine, frames, cold, paths):
    a = engine.adapter
    a.restore(cold)
    m = paths["f0"]
    if not np.array_equal(m[0], cold["mask"]) or not np.array_equal(
        sample(frames[0], m[0]), cold["measurement"]
    ):
        raise ValueError("cold")
    targets = points(len(frames))
    rows = []

    def step(t, mask):
        return engine.step(
            sample(frames[t], mask), mask, force=True, collect_action=True
        )

    for t in range(1, max(targets) + 1):
        if t + 1 in targets:
            # Only the noise at the decision frame changes. Discard its posterior.
            saved = a.clone()
            a.state = replace(
                a.state, seed=engine.jax.random.fold_in(a.state.seed, 407)
            )
            _, alternate, _, _ = step(t, m[t])
            install(a, saved)
        if t not in targets:
            _, following, _, _ = step(t, m[t])
            continue
        choices = {"f0": m[t], **{k: v[t] for k, v in paths.items()}}
        choices.update(
            casl=following,
            casl_refresh=alternate,
            neighbor_shift=neighbor(m[t]),
            uniform=np.arange(112) % 8 == 0,
        )
        parent = a.clone()
        seed = np.asarray(parent.seed).copy()
        cache = {}
        for label, mask in choices.items():
            key = mask.tobytes()
            if key not in cache:
                install(a, parent)
                if not np.array_equal(seed, a.state.seed):
                    raise ValueError("unpaired noise")
                pred, nxt, _, sec = step(t, mask)
                cache[key] = (pred, sec)
                if label == "f0":
                    continuation = a.clone()
                    following = nxt
        install(a, continuation)
        for label, mask in choices.items():
            pred, sec = cache[mask.tobytes()]
            ref = cache[m[t].tobytes()][0]
            values = assess(frames[t], pred, mask, ref, m[t])
            values.update(
                {
                    "vs_teacher_" + k: v
                    for k, v in matches(mask[None], choices["casl"][None]).items()
                }
            )
            ref2 = cache[choices["casl"].tobytes()][0]
            values["teacher_common_delta"] = assess(
                frames[t], pred, mask, ref2, choices["casl"]
            )["common_delta"]
            rows.append(
                dict(
                    group=label,
                    t=t,
                    columns=np.flatnonzero(mask).tolist(),
                    seed=seed.tolist(),
                    seconds=sec,
                    **values
                )
            )
    return rows


def main(out, data, checkpoint, phase):
    root, base, c, v = locked(out, data)
    if {
        f.relative_to(checkpoint).as_posix(): sha256(f)
        for f in checkpoint.rglob("*")
        if f.is_file()
    } != c["official"]:
        raise ValueError("checkpoint")
    names = read_json(out / "model_run.json")["paired"]
    if names != v["cases"][32:64]:
        raise ValueError("paired split")
    engine = Official(checkpoint)
    for i, n in enumerate(names):
        if (i < 2) != (str(phase) == "pilot"):
            continue
        file = out / "paired" / (n + ".json")
        trace = out / "traces" / (n + ".npz")
        if not committed(trace) or read_json(out / "cases" / (n + ".json"))[
            "sha"
        ] != sha256(trace):
            raise ValueError(n)
        if file.exists():
            if read_json(file)["sha"] != sha256(trace):
                raise ValueError("trace changed")
            continue
        start = time.monotonic()
        x = frames_for(data, "validation", n)
        cold = teacher_cold(read_case(root, v, data, n))
        rows = paired(engine, x, cold, archive_arrays(trace))
        wall = time.monotonic() - start
        atomic_json(file, dict(case=n, sha=sha256(trace), rows=rows, wall_s=wall))
        print("EVOLVE_C", i + 1, len(names), n, len(rows), wall, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
