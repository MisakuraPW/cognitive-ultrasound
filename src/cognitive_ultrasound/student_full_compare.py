"""Assemble a shared comparison after the four verified full-test jobs finish."""

from pathlib import Path
import sys

from .preparation.common import atomic_json, digest, read_json
from .provenance import sha256
from .student_full_val import validation_contract, verify_selection
from .student_protocol import (
    LARGE_PROTOCOLS,
    MID_PROTOCOL,
    pair_quality,
    report_bundle,
    verified_teacher,
)

MODELS = ("a-small", "a-large", "b-small", "c-small")


def compare(teacher, teacher_id, jobs):
    lock = verified_teacher(teacher)
    if lock["protocol"] not in LARGE_PROTOCOLS:
        raise ValueError("Expected a full teacher")
    val = validation_contract(teacher, lock)
    prefix = (
        "flow-student-1024" if lock["protocol"] == MID_PROTOCOL else "flow-student-full"
    )
    paths = {}
    validation = {}
    for candidate in MODELS:
        found = []
        for path in jobs.glob(f"{prefix}-{candidate}-{teacher_id}-*"):
            file = path / "selected.json"
            if (
                file.is_file()
                and read_json(file).get("validation_policy") == val["protocol"]
            ):
                found.append(path)
        if not found:
            print(
                f"Architecture selection waiting for full validation of {candidate}",
                flush=True,
            )
            return
        if len(found) != 1:
            raise ValueError(f"Multiple full-validation candidates for {candidate}")
        root = found[0]
        selected, best = verify_selection(root, val)
        paths[candidate] = root
        validation[candidate] = dict(
            quality=best["quality"],
            updates=best["updates"],
            checkpoint_sha256=selected["checkpoint_sha256"],
        )
    order = sorted(
        validation,
        key=lambda name: (
            -validation[name]["quality"]["all"]["psnr"],
            -validation[name]["quality"]["all"]["ssim"],
            validation[name]["quality"]["all"]["unobserved_mae"],
            name,
        ),
    )
    out = teacher / "comparison"
    choice = out / "architecture_selection.json"
    decision = dict(
        based_on=val["protocol"],
        validation_cases=len(val["cases"]),
        validation_warm_steps=val.get("warm_steps", 50),
        validation_frames=val["frames"],
        validation_identity=digest(val),
        ranking=order,
        candidates=validation,
    )
    if choice.is_file() and read_json(choice) != decision:
        raise ValueError("The full-validation architecture selection changed")
    atomic_json(choice, decision)
    report = {}
    for candidate in MODELS:
        root = paths[candidate]
        if not (root / "complete.json").is_file():
            print(f"Full comparison waiting for {candidate}", flush=True)
            return
        receipt = read_json(root / "complete.json")
        result = read_json(root / "test.json")
        if (
            receipt["group"] != "test"
            or receipt["candidate"] != candidate
            or receipt["cases"] != 500
            or receipt["result_sha256"] != sha256(root / "test.json")
            or receipt["checkpoint_sha256"] != sha256(root / "selected.pt")
            or receipt["checkpoint_sha256"]
            != validation[candidate]["checkpoint_sha256"]
            or result["teacher"] != digest(lock)
        ):
            raise ValueError("Full test artifact did not pass validation")
        for mode in result["modes"].values():
            if [row["case"] for row in mode["rows"]] != lock["groups"]["test"]:
                raise ValueError("Full test cases changed")
        report[candidate] = result
    if len({r["gpu"] for r in report.values()}) != 1:
        raise ValueError("Timing comparison requires the same GPU type")
    baseline = report[MODELS[0]]["modes"]["2"]
    rows = {}
    for name, value in report.items():
        modes = value["modes"]
        record = {
            k: value[k]
            for k in (
                "training",
                "curve",
                "selected_round",
                "gpu",
                "parameters",
                "stop",
            )
        }
        record["modes"] = {
            k: {
                key: m[key]
                for key in (
                    "cases",
                    "frames",
                    "quality",
                    "action",
                    "end_to_end_s",
                    "end_to_end_fps",
                    "references",
                )
            }
            for k, m in modes.items()
        }
        record["pairs_against_a_small_2nfe"] = pair_quality(
            modes["2"]["rows"], baseline["rows"]
        )
        rows[name] = record
    paired = {}
    if lock["protocol"] == MID_PROTOCOL:
        completed = list(
            d
            for d in jobs.glob(f"{prefix}-existing-{teacher_id}-*")
            if (d / "complete.json").is_file()
        )
        if len(completed) > 1:
            raise ValueError("More than one completed existing-weight comparison")
        if completed:
            root = completed[0]
            marker = read_json(root / "complete.json")
            path = root / "summary.json"
            old = read_json(path)
            if (
                marker["sha256"] != sha256(path)
                or old["validation"] != digest(val)
                or old["warm_steps"] != 4
            ):
                raise ValueError(
                    "Existing-weight comparison used different validation conditions"
                )
            for candidate, new in rows.items():
                section = f"round-{new['selected_round']}-2nfe"
                new_rows = [
                    read_json(
                        paths[candidate]
                        / "replay"
                        / section
                        / Path(case).with_suffix(".json")
                    )
                    for case in val["cases"]
                ]
                baseline_rows = old["candidates"][candidate]["rows"]
                pairs = pair_quality(new_rows, baseline_rows)
                paired[candidate] = dict(
                    cases=len(pairs),
                    frames=val["frames"],
                    warm_steps=4,
                    nfe=2,
                    pairs=pairs,
                )
    atomic_json(
        out / "summary.json",
        dict(
            teacher=digest(lock),
            candidates=rows,
            paired_1024_minus_512_validation=paired,
        ),
    )
    lines = [
        (
            "# 1024 例 CASL 蒸馏 · 官方测试折"
            if lock["protocol"] == MID_PROTOCOL
            else "# 全量 CASL 蒸馏 · 官方测试折"
        ),
        "",
        "500 个完整视频；主比较使用 2 NFE。",
        "",
        f"架构按 {len(val['cases'])} 例完整验证视频、{val.get('warm_steps',50)} 步暖帧回放的 PSNR 锁定为 "
        + "、".join(order)
        + "。测试用 50 步。",
        "",
        "| 骨干 | PSNR | SSIM | 未测 MAE | 动作 p95 ms | 端到端 FPS |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        m = row["modes"]["2"]
        q = m["quality"]["all"]
        lines.append(
            f"| {name} | {q['psnr']:.3f} | {q['ssim']:.4f} | {q['unobserved_mae']:.5f} | "
            f"{m['action']['p95_s']*1000:.2f} | {m['end_to_end_fps']:.2f} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report_bundle(out, ["architecture_selection.json", "summary.json", "report.md"])
    print(out / "report.md", flush=True)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
