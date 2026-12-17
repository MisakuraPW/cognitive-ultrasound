"""Frozen validation-only contract and atomic case receipts for the crossover."""

from pathlib import Path
import numpy as np
from .acceleration_cohort import lock_cohort
from .config import ROOT
from .belief_lock import locked, bind, TEACHER, WEIGHT, VAL
from .hybrid_contract import truth, official_seed, sample
from .preparation.common import read_json, atomic_json, digest
from .student_protocol import committed, commit_array, archive_arrays
from .provenance import sha256
from .speedbench import fingerprint

ORDER = "9e58e1c3150c9b382c588343b27b45f596da7f4da40e30eb61b99c06b49bb47d"
PRIMARY = ("II", "PI", "IP", "PP")
ARMS = PRIMARY + ("global", "block4", "block16", "legacy", "seed", "physical", "top")
BACK = ("II", "PP", "official", "physical")


def plan():
    c = lock_cohort(
        ROOT / "configs/student_1024.yaml", ROOT / "configs/splits/split.yaml"
    )
    v = c["cases"]["development"]
    names = v[-64:]
    if len(v) != 500 or digest(names) != ORDER or set(names) & set(v[:204]):
        raise ValueError("case order")
    return c["identity"], v, names


def setup(out, data):
    root, base, c, v = locked(out, data)
    ident, full, names = plan()
    if (
        ident != c["cohort"]
        or v["cases"] != full[104:204]
        or set(names) & set(c["groups"]["train"] + c["groups"]["test"])
    ):
        raise ValueError("population mismatch")
    info = dict(
        teacher=TEACHER,
        f0=WEIGHT,
        old_validation=VAL,
        names=names,
        order=ORDER,
        cap=64,
        precision="fp32",
        fm=list(ARMS),
        backend=list(BACK),
        old_core_intersection=sorted(set(full[:128]) & set(names)),
        prior_validation_intersection=sorted(set(names) & set(v["cases"])),
        delay1885012_overlap=64,
        data=c["data"],
        seed=c["seed"],
        official=c["official"],
        revision=(out / "revision.txt").read_text().strip(),
        files={n: fingerprint(data / "val" / n) for n in names},
    )
    bind(out, info)
    return base, info


def jobs(info, phase):
    if phase not in ("pilot", "rest"):
        raise ValueError(phase)
    return [
        (i, n) for i, n in enumerate(info["names"]) if (i < 2) == (phase == "pilot")
    ]


def artifact(out, part, n):
    return out / part / Path(n).with_suffix(".npz")


def fetch(path, identity):
    if not committed(path):
        return None
    if read_json(path.with_suffix(".json"))["source"] != identity:
        raise ValueError("identity mismatch " + str(path))
    return archive_arrays(path)


def read(out, data, n, info, *, full=False):
    if full and not info.get("full_video"):
        raise ValueError("full sequence not locked")
    x = truth(data, "development", n, 2**31-1) if full else truth(data, "development", n)
    p = artifact(out, "cold", n)
    a = fetch(p, digest([info, n]))
    if (
        a is None
        or int(a["seed"]) != official_seed(info["seed"], n)
        or not np.array_equal(sample(x[0], a["mask"]), a["measurement"])
        or not np.array_equal(a["valid"], [False, False, True])
        or a["resume_posterior_samples"].shape != (2, 112, 112, 3)
        or not np.isfinite(x).all()
    ):
        raise ValueError(n)
    return x, a, digest([info, n, sha256(p)])
