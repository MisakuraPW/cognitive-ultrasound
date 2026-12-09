"""Immutable data, cache receipts and predeclared shortlisting for student selection."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import h5py
import numpy as np

from .acceleration_cohort import FOLDS
from .hybrid_contract import cohort, official_seed, truth
from .preparation.common import atomic_json, atomic_replace, digest, read_json
from .provenance import sha256
from .speedbench import fingerprint, statistics

CANDIDATES = tuple(
    f"{family}-{size}" for family in "abc" for size in ("small", "large")
)
MILESTONES = (25, 50, 75, 100)
COLD_JOB = 1918945
ATTRIBUTION_JOB = 1929512
TRAIN_FRAMES = 45599
RNG_SEED = 4071
GRADIENT_FRAMES = 8
METRICS = ("psnr", "ssim", "unobserved_mae")
LEGACY_PROTOCOL = "casl-student-architecture-v1"
CLIP_PROTOCOL = "casl-student-clips-v2"
FULL_PROTOCOL = "casl-student-full-v1"
MID_PROTOCOL = "casl-student-1024-v1"
LARGE_PROTOCOLS = (FULL_PROTOCOL, MID_PROTOCOL)
LEGACY_TEACHER = 1930342
CLIP_FIELDS = (
    ("posterior", "<f4", (2, 112, 112)),
    ("measurements", "<f4", (14, 112)),
    ("mask", "?", (112,)),
    ("raw_scores", "<f4", (112,)),
)


def role(group):
    return group if group in ("train", "test") else "development"


def frames_for(data, group, name):
    # The cap cannot truncate any supported EchoNet AVI.
    return truth(data, role(group), name, 64 if group == "develop" else 2**31 - 1)


def validate_clip_config(config):
    keys = {
        "train_cases",
        "validation_cases",
        "batch",
        "microbatch",
        "warmup",
        "supervised",
        "validation_interval",
        "max_updates",
        "minimum_validations",
        "patience",
        "min_psnr_improvement_db",
        "learning_rate",
        "seed",
    }
    integer = keys - {"learning_rate", "min_psnr_improvement_db", "warmup"}
    if (
        set(config) != keys
        or any(type(config[k]) is not int or config[k] < 1 for k in integer)
        or type(config["warmup"]) is not int
        or config["warmup"] < 0
        or (config["train_cases"], config["validation_cases"]) != (512, 16)
        or config["batch"] > config["train_cases"]
        or config["batch"] % config["microbatch"] != 0
        or config["max_updates"] % config["validation_interval"] != 0
        or config["minimum_validations"] * config["validation_interval"]
        > config["max_updates"]
        or any(
            not np.isfinite(config[k]) or config[k] <= 0
            for k in keys - integer - {"warmup"}
        )
    ):
        raise ValueError("Invalid locked student clip configuration")


def identity(data, checkpoint, source, config=None):
    locked = cohort()
    train_cases = config["train_cases"] if config is not None else 256
    cases = dict(
        train=locked["cases"]["train"][:train_cases],
        develop=locked["cases"]["development"][40:72],
        confirm=locked["cases"]["development"][72:104],
    )
    if locked["seed"] != 20261126 or tuple(map(len, cases.values())) != (
        train_cases,
        32,
        32,
    ):
        raise ValueError("Unexpected locked cohort")
    if set(cases["develop"]) & set(cases["confirm"]) or (
        set(locked["cases"]["test"]) & set(sum(cases.values(), []))
    ):
        raise ValueError("Development, confirmation and official test roles overlap")
    archived = read_json(source / "manifest.json")
    weights = {
        f.relative_to(checkpoint).as_posix(): sha256(f)
        for f in checkpoint.rglob("*")
        if f.is_file()
    }
    source_receipt = read_json(source / "complete.json")
    prior_summary = sha256(source / "summary.json")
    if (
        archived["checkpoint"] != weights
        or archived["cohort"] != locked
        or prior_summary != source_receipt["summary_sha256"]
        or Path(archived["data"]).resolve() != data.resolve()
        or archived["lines"] != 14
        or (
            archived["cold_steps"],
            archived["warm_steps"],
            archived["posterior_particles"],
        )
        != (500, 50, 2)
    ):
        raise ValueError("Cold archive does not match current teacher and cohort")
    files = {}
    for group, names in cases.items():
        for name in names:
            input_file = data / FOLDS[role(group)] / name
            with h5py.File(input_file) as f:
                count = f["data/image"].shape[0]
            files[name] = dict(
                count=min(count, 64) if group == "develop" else count,
                file=fingerprint(input_file),
            )
    if sum(files[n]["count"] for n in cases["train"][:256]) != TRAIN_FRAMES:
        raise ValueError(f"Training frame total changed from {TRAIN_FRAMES}")
    record = dict(
        protocol=LEGACY_PROTOCOL,
        cohort=locked["identity"],
        groups=cases,
        data=str(data.resolve()),
        files=files,
        official=weights,
        seed=archived["seed"],
        torch_seed=RNG_SEED,
        cold_steps=500,
        warm_steps=50,
        particles=2,
        budget=14,
        cold_job=COLD_JOB,
        cold_source_manifest=sha256(source / "manifest.json"),
        learning_cases=cases["develop"][:4],
        milestones=list(MILESTONES),
        training_frames=TRAIN_FRAMES,
        updates_per_case_chunk=GRADIENT_FRAMES,
    )
    if config is not None:
        validate_clip_config(config)
        record.update(
            protocol=CLIP_PROTOCOL,
            training_frames=sum(files[n]["count"] for n in cases["train"]),
            learning_cases=cases["develop"][: config["validation_cases"]],
            clip_config=config,
        )
        record.pop("milestones")
        record.pop("updates_per_case_chunk")
    return record


def reusable_teacher(new, previous):
    shared = (
        "cohort",
        "data",
        "official",
        "seed",
        "cold_steps",
        "warm_steps",
        "particles",
        "budget",
        "cold_job",
        "cold_source_manifest",
    )
    if (
        previous["protocol"] != LEGACY_PROTOCOL
        or any(new[k] != previous[k] for k in shared)
        or new["groups"]["train"][:256] != previous["groups"]["train"]
        or any(
            new["groups"][g] != previous["groups"][g] for g in ("develop", "confirm")
        )
        or any(new["files"][n] != stamp for n, stamp in previous["files"].items())
    ):
        raise ValueError(
            "Legacy teacher corpus/data/weights differ from the requested subset"
        )


def artifact(root, section, group, name, suffix=".npz"):
    return root / section / group / Path(name).with_suffix(suffix)


def archive_arrays(file):
    with np.load(file, allow_pickle=False) as source:
        return {field: source[field] for field in source.files}


def measurement_digest(measurements):
    return hashlib.sha256(
        memoryview(np.ascontiguousarray(measurements)).cast("B")
    ).hexdigest()


def compact_validation_trace(values, source):
    """Save acquisition indices and a receipt for bitwise-identical replay."""
    measurement = values.pop("measurement")
    values["frame_index"] = np.arange(len(measurement), dtype=np.int32)
    return dict(
        source=source,
        measurement_sha256=measurement_digest(measurement),
        acquisition_index_order="chronological frames, physical angle columns",
    )


def restore_validation_trace(values, receipt, frames, source):
    masks = values["mask"]
    if (
        receipt["source"] != source
        or not np.array_equal(values["frame_index"], np.arange(len(frames)))
        or masks.shape != (len(frames), 112)
        or masks.dtype != bool
        or not np.all(masks.sum(1) == 14)
    ):
        raise ValueError(
            "Validation acquisition indices or physical data identity changed"
        )
    measurements = np.where(masks[:, None, :, None], frames, 0)
    if measurement_digest(measurements) != receipt["measurement_sha256"]:
        raise ValueError(
            "Validation replay could not recover bitwise-identical recorded observations"
        )
    return measurements


def committed(file):
    receipt = file.with_suffix(".json")
    if not receipt.is_file():
        return False
    if sha256(file) != read_json(receipt)["sha256"]:
        raise ValueError(f"Artifact hash changed: {file}")
    return True


def commit_array(path, values, **metadata):
    from .preparation.common import atomic_npz

    atomic_npz(path, **values)
    atomic_json(path.with_suffix(".json"), dict(sha256=sha256(path), **metadata))


def validate_arrays(arrays, count):
    posterior, raw, mask, action = (
        arrays[k] for k in ("posterior", "raw_scores", "mask", "next_action")
    )
    if (
        posterior.shape != (count, 2, 112, 112)
        or posterior.dtype != np.float32
        or raw.shape != (count, 112)
        or raw.dtype != np.float32
        or not np.isfinite(posterior).all()
        or not np.isfinite(raw).all()
        or not np.array_equal(arrays["frame_index"], np.arange(count))
        or not np.isfinite(arrays["measurements"]).all()
    ):
        raise ValueError(
            "Teacher must carry contiguous FP32 per-frame samples and scores"
        )
    if (
        mask.dtype != bool
        or action.dtype != bool
        or mask.shape != (count, 112)
        or action.shape != mask.shape
        or np.any(mask.sum(1) != 14)
        or np.any(action.sum(1) != 14)
        or not np.array_equal(mask[1:], action[:-1])
        or arrays["measurements"].shape != (count, 14, 112)
    ):
        raise ValueError("Teacher action and actual observation contract was violated")


def read_case(root, contract, data, group, name, *, verify=True):
    file = artifact(root, "teacher", group, name)
    if verify and not committed(file):
        raise ValueError(f"Uncommitted teacher case {name}")
    arrays = archive_arrays(file)
    if group != "test" or contract["protocol"] not in LARGE_PROTOCOLS:
        validate_arrays(arrays, contract["files"][name]["count"])
    expected_seed = official_seed(contract["seed"], name)
    if int(arrays["seed"]) != expected_seed:
        raise ValueError(f"Teacher case seed changed: {name}")
    if verify:
        data_file = data / FOLDS[role(group)] / name
        if fingerprint(data_file) != contract["files"][name]["file"]:
            raise ValueError(f"Teacher input changed: {name}")
    return arrays


def verified_teacher(root):
    contract = read_json(root / "manifest.json")
    receipt = read_json(root / "complete.json")
    if contract["protocol"] not in (
        LEGACY_PROTOCOL,
        CLIP_PROTOCOL,
        FULL_PROTOCOL,
        MID_PROTOCOL,
    ) or receipt["identity"] != digest(contract):
        raise ValueError("Invalid or incomplete shared teacher cache")
    expected = {
        LEGACY_PROTOCOL: 320,
        CLIP_PROTOCOL: 576,
        FULL_PROTOCOL: 7517,
        MID_PROTOCOL: 1524,
    }[contract["protocol"]]
    if (
        receipt["training_frames"] != contract["training_frames"]
        or receipt["cases"] != expected
    ):
        raise ValueError("Incomplete teacher cohort")
    if contract["protocol"] == CLIP_PROTOCOL:
        validate_clip_config(contract["clip_config"])
        if receipt.get("clip_shards") != len(contract["groups"]["train"]):
            raise ValueError("Incomplete random-access training cache")
    expected_train = {FULL_PROTOCOL: 6985, MID_PROTOCOL: 1024}
    if (
        contract["protocol"] in LARGE_PROTOCOLS
        and receipt.get("train_cases") != expected_train[contract["protocol"]]
    ):
        raise ValueError("Incomplete full teacher cohort")
    return contract


def grouped_quality(rows):
    return {
        phase: {
            metric: float(np.mean([r["quality"][phase][metric] for r in rows]))
            for metric in METRICS
        }
        for phase in ("all", "early", "middle", "late")
    }


def action_stats(rows):
    times = [x for r in rows for x in r["warm_action_s"]]
    return statistics(times)


def pair_quality(rows, other):
    rhs = {r["case"]: r for r in other}
    if len(rhs) != len(rows):
        raise ValueError("Unequal paired case counts")
    paired = []
    for r in rows:
        base = rhs[r["case"]]
        if (r["frames"], r["lines"]) != (base["frames"], base["lines"]):
            raise ValueError("Comparison changed frames or budget")
        paired.append(
            dict(
                case=r["case"],
                **{
                    k: r["quality"]["all"][k] - base["quality"]["all"][k]
                    for k in METRICS
                },
            )
        )
    return paired


def choose_checkpoint(curves):
    best = max(curves, key=lambda r: r["quality"]["all"]["psnr"])
    target = best["quality"]["all"]
    admissible = [
        r
        for r in curves
        if r["quality"]["all"]["psnr"] >= target["psnr"] - 0.10
        and r["quality"]["all"]["ssim"] >= target["ssim"] - 0.005
    ]
    return min(admissible, key=lambda r: r["milestone"])["milestone"]


def shortlist(rows):
    """Filter by 2-NFE quality, then use latency and observed learning progress."""
    if set(rows) != set(CANDIDATES):
        raise ValueError("All six development runs are required")
    if len({r["gpu"] for r in rows.values()}) != 1:
        raise ValueError("Latency shortlisting requires one GPU model")

    def value(name, key):
        return rows[name]["modes"]["2"]["quality"]["all"][key]

    def latency(name):
        return rows[name]["modes"]["2"]["action"]["p95_s"]

    best = max(
        rows, key=lambda n: (value(n, "psnr"), -value(n, "unobserved_mae"), -latency(n))
    )
    top_psnr = value(best, "psnr")
    top_mae = value(best, "unobserved_mae")
    eligible = [
        n
        for n in rows
        if value(n, "psnr") >= top_psnr - 0.35
        and value(n, "unobserved_mae") <= 1.05 * top_mae
    ]
    fastest = min(eligible, key=lambda n: (latency(n), -value(n, "psnr"), n))
    chosen = [
        dict(candidate=fastest, reason="fastest 2-NFE p95 within the quality band")
    ]
    if fastest != best and top_psnr - value(fastest, "psnr") >= 0.10:
        chosen.append(
            dict(
                candidate=best,
                reason="highest-quality capacity reference with >=0.10 dB gain",
            )
        )
    elif fastest == best:

        def gain(name):
            curve = rows[name]["curve"]
            return (
                curve[-1]["quality"]["all"]["psnr"]
                - curve[-2]["quality"]["all"]["psnr"]
            )

        chasing = [
            n
            for n in rows
            if n != best
            and latency(n) <= 0.90 * latency(best)
            and value(n, "psnr") >= top_psnr - 0.60
            and value(n, "unobserved_mae") <= 1.08 * top_mae
            and gain(n) >= 0.10
        ]
        if chasing:
            alternative = min(chasing, key=lambda n: (latency(n), -gain(n), n))
            chosen.append(
                dict(
                    candidate=alternative,
                    reason=">=10% faster, <=0.60 dB deficit, improving by >=0.10 dB late",
                )
            )
    return chosen


def report_bundle(output, files):
    manifest = {name: sha256(output / name) for name in files}
    archive = output / "analysis.tar.gz"
    scratch = archive.with_suffix(".tmp")
    with tarfile.open(scratch, "w:gz") as bundle:
        for name in files:
            bundle.add(output / name, arcname=name)
        data = json.dumps(manifest, sort_keys=True).encode()
        info = tarfile.TarInfo("SHA256.json")
        info.size = len(data)
        bundle.addfile(info, io.BytesIO(data))
    with tarfile.open(scratch, "r:gz") as bundle:
        for name, checksum in manifest.items():
            if hashlib.sha256(bundle.extractfile(name).read()).hexdigest() != checksum:
                raise ValueError("Analysis bundle failed verification")
    atomic_replace(scratch, archive)
    atomic_json(
        output / "analysis_receipt.json", dict(sha256=sha256(archive), members=manifest)
    )


def select(teacher, model_roots):
    contract = verified_teacher(teacher)
    data, lookup = {}, {}
    for folder in model_roots:
        complete = read_json(folder / "complete.json")
        summary = folder / "development.json"
        result = read_json(summary)
        candidate = result["candidate"]
        best = folder / "selected.pt"
        if (
            candidate in data
            or result["teacher"] != digest(contract)
            or (
                contract["protocol"] == CLIP_PROTOCOL
                and result.get("protocol") != CLIP_PROTOCOL
            )
            or complete["candidate"] != candidate
            or complete["group"] != "develop"
            or complete["cases"] != len(contract["groups"]["develop"])
            or any(
                [row["case"] for row in result["modes"][nfe]["rows"]]
                != contract["groups"]["develop"]
                for nfe in ("1", "2")
            )
            or sha256(summary) != complete["result_sha256"]
            or sha256(best) != complete["checkpoint_sha256"]
        ):
            raise ValueError("Student receipt does not meet common-branch rules")
        data[candidate] = result
        lookup[candidate] = dict(
            folder=str(folder.resolve()),
            model_sha=sha256(best),
            results_sha=sha256(summary),
        )
    selected = shortlist(data)
    record = dict(teacher=digest(contract), shortlisted=selected, models=lookup)
    file = teacher / "shortlist.json"
    if file.is_file() and read_json(file) != record:
        raise ValueError("Previously locked shortlist changed")
    atomic_json(file, record)
    lines = [
        "# 流匹配学生架构选型 · 开发集",
        "",
        "同一冻结教师与重建后端，主比较使用 2 NFE。",
        "",
        "| 模型 | 参数量 | 2 NFE PSNR | SSIM | 未测 MAE | 2 NFE P95 ms | 1 NFE P95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in sorted(data.items()):
        mode = result["modes"]["2"]
        q = mode["quality"]["all"]
        lines.append(
            f"| {name} | {result['parameters']['total']:,} | {q['psnr']:.3f} | "
            f"{q['ssim']:.4f} | {q['unobserved_mae']:.5f} | {mode['action']['p95_s']*1000:.2f} | "
            f"{result['modes']['1']['action']['p95_s']*1000:.2f} |"
        )
    lines.extend(
        [
            "",
            "入围 " + "、".join(x["candidate"] for x in selected),
            "完整逐例配对、阶段验证曲线和速度明细见相应开发作业。",
        ]
    )
    (teacher / "selection_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    report_bundle(teacher, ["shortlist.json", "selection_report.md"])
    print(json.dumps(selected, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("teacher", type=Path)
    p.add_argument("models", type=Path, nargs=6)
    a = p.parse_args()
    select(a.teacher, a.models)
