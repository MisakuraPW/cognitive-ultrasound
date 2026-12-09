"""Assemble a shared comparison after the four verified full-test jobs finish."""

from pathlib import Path
import sys

from .preparation.common import atomic_json, digest, read_json
from .provenance import sha256
from .student_protocol import (
    FULL_PROTOCOL,
    pair_quality,
    report_bundle,
    verified_teacher,
)

MODELS = ("a-small", "a-large", "b-small", "c-small")


def compare(teacher, teacher_id, jobs):
    lock = verified_teacher(teacher)
    if lock["protocol"] != FULL_PROTOCOL:
        raise ValueError("Expected a full teacher")
    report = {}
    for candidate in MODELS:
        marks = sorted(
            d
            for d in jobs.glob(f"flow-student-full-{candidate}-{teacher_id}-*")
            if (d / "complete.json").is_file()
        )
        if not marks:
            print(f"Full comparison waiting for {candidate}", flush=True)
            return
        if len(marks) != 1:
            raise ValueError(f"Multiple completed full comparisons for {candidate}")
        root = marks[0]
        receipt = read_json(root / "complete.json")
        result = read_json(root / "test.json")
        if (
            receipt["group"] != "test"
            or receipt["candidate"] != candidate
            or receipt["cases"] != 500
            or receipt["result_sha256"] != sha256(root / "test.json")
            or receipt["checkpoint_sha256"] != sha256(root / "selected.pt")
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
    out = teacher / "comparison"
    atomic_json(out / "summary.json", dict(teacher=digest(lock), candidates=rows))
    lines = [
        "# 全量 CASL 蒸馏 · 官方测试折",
        "",
        "500 个完整视频；主比较使用 2 NFE。",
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
    report_bundle(out, ["summary.json", "report.md"])
    print(out / "report.md", flush=True)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
