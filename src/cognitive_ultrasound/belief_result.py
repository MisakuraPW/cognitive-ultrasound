"""Final statistics are calculated only after validation lock."""

import csv
import numpy as np
from .student_protocol import report_bundle, pair_quality, artifact
from .student_report import mode_summary, confidence
from .belief_probe import means
from .belief_lock import WEIGHT, TEACHER
from .provenance import sha256
from .preparation.common import read_json, atomic_json


def report(out, base, contract, val, weight, gpu):
    names = contract["groups"]["test"]
    result = mode_summary(out, "test", names, 2, weight, gpu)
    if result["frames"] != 88167 or result["cases"] != 500:
        raise ValueError("Incomplete test")
    receipt = read_json(base / "complete.json")
    if (
        receipt["result_sha256"] != sha256(base / "test.json")
        or receipt["checkpoint_sha256"] != WEIGHT
    ):
        raise ValueError("F0 result hash mismatch")
    f0 = read_json(base / "test.json")
    if f0["teacher"] != TEACHER or f0["gpu"] != gpu:
        raise ValueError("Unpaired F0")
    baseline = f0["modes"]["2"]
    for row in result["rows"]:
        path = artifact(out, "acquired", "test-2nfe", row["case"])
        if (
            sha256(path) != row["acquired_sha"]
            or row["frames"] != contract["files"][row["case"]]["count"]
        ):
            raise ValueError("Invalid replay")
    pairs = pair_quality(result["rows"], baseline["rows"])
    result["references"]["F0"] = dict(
        quality=baseline["quality"],
        action=baseline["action"],
        end_to_end_fps=baseline["end_to_end_fps"],
        paired_delta=confidence(pairs),
    )
    result["pairs"]["F0"] = pairs
    with (out / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["control", *pairs[0].keys()])
        w.writeheader()
        for control, rows in result["pairs"].items():
            for r in rows:
                w.writerow(dict(control=control, **r))
    rows = [
        read_json(out / "diagnosis" / (n + ".json"))
        for n in contract["groups"]["train"][-128:]
    ]
    atomic_json(out / "diagnostics.json", dict(cases=rows, training_tail=means(rows)))
    sel = read_json(out / "selected.json")
    stamp = read_json(out / "model_run.json")
    atomic_json(
        out / "test.json",
        dict(
            model=stamp, checkpoint=weight, selection_epoch=sel["milestone"], **result
        ),
    )
    q = result["quality"]["all"]
    d = result["references"]["F0"]["paired_delta"]["psnr"]
    lines = [
        f"# {stamp['candidate']} · 1024 例二阶段",
        f"100 例完整验证视频，暖 4 步，第 {sel['milestone']} 轮入选。锁权后 500 例完整测试，冷 500 步，暖 50 步。",
        f"测试 PSNR {q['psnr']:.4f} dB，SSIM {q['ssim']:.5f}，未测 MAE {q['unobserved_mae']:.6f}。相对 F0 病例配对 PSNR 差 {d['mean']:+.4f} dB，病例重采样 95% 区间 [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]。",
        f"每次转移 {stamp['transition']}。动作均值 {result['action']['mean_s']*1000:.2f} ms，p95 {result['action']['p95_s']*1000:.2f} ms。含复用冷帧、采集和事后重建共 {result['end_to_end_fps']:.2f} FPS，不含作业启动、磁盘及计分。",
        "diagnostics.json 使用训练折末 128 例，反映信念拟合和时间稳定性。它不参与择权，也不表示独立测试泛化。不同掩膜的未测 MAE 覆盖的像素不同。",
    ]
    (out / "report.md").write_text("\n\n".join(lines), encoding="utf8")
    report_bundle(
        out,
        [
            "model_run.json",
            "training.json",
            "selected.json",
            "pairs.csv",
            "diagnostics.json",
            "test.json",
            "report.md",
        ],
    )
    atomic_json(
        out / "complete.json",
        dict(weight=weight, **read_json(out / "analysis_receipt.json")),
    )
    print("BELIEF_STAGE2_OK", stamp["candidate"], q)
