"""Immutable identity for second-stage work. No evaluation data for training."""

from .preparation.common import digest, read_json, atomic_json
from .provenance import sha256
from .student_protocol import verified_teacher
from .student_full_val import validation_contract, verify_selection

TEACHER = "600c0fcc229229bd1b4676625cf41a3515e68813994d982da49fdfa6341cc868"
WEIGHT = "e04e178b4f3d2dd8cbb92ae7fc01a80163c626a7474d3b4420db07315298cabd"
VAL = "d42909a8f4c373783f334a33c716061199de892a2e454633424b4ac526262615"
PILOT = 8
CAP = 64


def locked(out, data):
    jobs = out.parent
    teacher = jobs / "flow-student-1024-teacher-1937651"
    base = jobs / "flow-student-1024-a-large-1937651-1937654"
    c = verified_teacher(teacher)
    v = validation_contract(teacher, c)
    if digest(c) != TEACHER or digest(v) != VAL or str(data.resolve()) != c["data"]:
        raise ValueError("Wrong data or teacher cohort")
    sel, _ = verify_selection(base, v)
    if (
        sel["checkpoint_sha256"] != WEIGHT
        or sel["milestone"] != 2
        or read_json(base / "model_run.json")["teacher"] != TEACHER
    ):
        raise ValueError("F0 identity mismatch")
    return teacher, base, c, v


def bind(out, record):
    path = out / "model_run.json"
    if path.exists() and read_json(path) != record:
        raise ValueError("Run identity changed")
    atomic_json(path, record)


def replay_probe(out, data, checkpoint):
    """M5. Own trajectory with original cold. Fixed teacher trajectory with new seed."""
    import numpy as np
    from .student_protocol import read_case, archive_arrays, commit_array, committed
    from .student_casl import teacher_cold
    from .student_full_teacher import engines

    teacher, _, c, _ = locked(out, data)
    if {
        f.relative_to(checkpoint).as_posix(): sha256(f)
        for f in checkpoint.rglob("*")
        if f.is_file()
    } != c["official"]:
        raise ValueError("Wrong CASL weights")
    engine, entropy = engines(checkpoint)
    for name in c["groups"]["train"][-128:][:PILOT]:
        target = out / "paired" / (name + ".npz")
        if committed(target):
            continue
        a = read_case(teacher, c, data, "train", name)
        file = out / "probe" / (name + ".npz")
        if not committed(file):
            raise ValueError("Missing student probe")
        own = archive_arrays(file)
        seed = (int(a["seed"]) + 137) % 2147483647
        n = len(own["mask"])
        fixed = np.zeros((n, 112, 112), np.float32)
        fixed.swapaxes(1, 2)[a["mask"][:n]] = a["measurements"][:n].reshape(-1, 112)
        if not np.array_equal(own["mask"][0], a["mask"][0]) or not np.array_equal(
            own["observed"][0], fixed[0]
        ):
            raise ValueError("Cold observation changed")
        results = {}
        for tag, masks, values in [
            ("own", own["mask"], own["observed"]),
            ("seed", a["mask"][:n], fixed),
        ]:
            if not np.all(masks.sum(1) == 14) or np.any(values * (~masks[:, None])):
                raise ValueError("Invalid observations")
            if tag == "seed":
                engine.adapter.reset(seed)
                particles = []
                actions = []
            else:
                engine.adapter.restore(teacher_cold(a))
                particles = [a["posterior"][0]]
                actions = [a["next_action"][0]]
            for t in range(len(particles), n):
                _, act, _, _ = engine.step(
                    values[t, ..., None], masks[t], force=True, collect_action=True
                )
                particles.append(
                    np.asarray(engine.adapter.state.posterior_samples)[..., -1]
                )
                actions.append(act)
            p = np.stack(particles)
            results[tag + "_posterior"] = p
            results[tag + "_actions"] = np.stack(actions)
            results[tag + "_scores"] = np.asarray(entropy(engine.jax.numpy.asarray(p)))
        commit_array(
            target, results, seed=seed, original_seed=int(a["seed"]), probe=sha256(file)
        )
        print("PAIRED_REPLAY", name, n)


if __name__ == "__main__":
    from pathlib import Path
    import sys

    replay_probe(*map(Path, sys.argv[1:]))
