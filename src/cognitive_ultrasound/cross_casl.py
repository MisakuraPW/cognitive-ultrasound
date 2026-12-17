"""One official cold frame and at most four full causal routes per validation video."""

import time, sys
from pathlib import Path
import numpy as np
from .cross_lock import setup, jobs, read, artifact, fetch, commit_array, BACK
from .hybrid_casl import Official
from .hybrid_contract import sample, truth, official_seed
from .preparation.common import digest, atomic_json, read_json
from .provenance import sha256


def replay(engine, x, a, mask=None):
    engine.adapter.restore(a)
    pred = [a["prediction"]]
    actual = [a["mask"]]
    seeds = []
    cost = []
    next_mask = a["next_mask"]
    if mask is not None and not np.array_equal(mask[0], actual[0]):
        raise ValueError("cold mismatch")
    for t in range(1, len(x)):
        pick = next_mask if mask is None else mask[t]
        y = sample(x[t], pick)
        seeds.append(np.asarray(engine.adapter.state.seed))
        value, next_mask, _, dt = engine.step(
            y, pick, force=mask is not None, collect_action=True
        )
        if not np.array_equal(value[y != 0], y[y != 0]):
            raise ValueError("projection")
        actual.append(pick)
        pred.append(value)
        cost.append(dt)
    return dict(
        images=np.stack(pred),
        masks=np.stack(actual),
        keys=np.stack(seeds),
        step_s=np.asarray(cost),
    )


def main(out, data, checkpoint, phase, stage, *, contract=setup, routes=BACK):
    _, info = contract(out, data)
    if {
        p.relative_to(checkpoint).as_posix(): sha256(p)
        for p in checkpoint.rglob("*")
        if p.is_file()
    } != info["official"]:
        raise ValueError("official weights")
    engine = None
    for i, n in jobs(info, phase):
        if stage == "cold":
            path = artifact(out, "cold", n)
            source = digest([info, n])
            if fetch(path, source) is None:
                if engine is None:
                    engine = Official(checkpoint)
                x = truth(data, "development", n, 2)
                a = engine.cold(x[0], official_seed(info["seed"], n))
                commit_array(path, a, source=source, case=n)
                print("CROSS_COLD", i + 1, n, a["seconds"], flush=True)
            continue
        x, a, source = read(out, data, n, info)
        path = artifact(out, "fm", n)
        fm = fetch(path, source)
        if fm is None:
            raise ValueError(n)
        keys = None
        for arm in routes:
            p = artifact(out, arm, n)
            key = digest([source, sha256(path), arm])
            r = fetch(p, key)
            if r is None:
                if engine is None:
                    engine = Official(checkpoint)
                start = time.monotonic()
                r = replay(engine, x, a, None if arm == "official" else fm[arm])
                if keys is not None and not np.array_equal(keys, r["keys"]):
                    raise ValueError("RNG mismatch")
                commit_array(p, r, case=n, source=key, seconds=time.monotonic() - start)
                print(
                    "CROSS_BACK",
                    i + 1,
                    n,
                    arm,
                    len(x) - 1,
                    time.monotonic() - start,
                    flush=True,
                )
            if keys is not None and not np.array_equal(keys, r["keys"]):
                raise ValueError("seed")
            keys = r["keys"]
    if engine is not None:
        atomic_json(
            out / (stage + "_" + phase + ".json"),
            dict(
                device=engine.jax.devices()[0].device_kind,
                fp32="highest",
                jax=engine.jax.__version__,
            ),
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), *sys.argv[4:])
