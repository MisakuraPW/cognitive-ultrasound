"""Shared contracts and offline reporting for the flow acquisition audit."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .hybrid_contract import METRICS, archive, cohort
from .preparation.common import atomic_json, digest, read_json
from .provenance import sha256
from .speedbench import statistics

REFERENCE = 1918945
SEED = 407
MODES = (
    "flow_future",
    "flow_current",
    "variance_first",
    "learned112",
    "decoded_entropy",
    "official_entropy",
    "official_features",
    "rotate",
)
ELIGIBLE = MODES[1:5]


def protocol():
    locked = cohort()
    dev = locked["cases"]["development"]
    return dict(
        cohort=locked["identity"],
        groups=dict(
            train=locked["cases"]["train"][:80], develop=dev[:20], confirm=dev[20:40]
        ),
        caps=dict(train=20, develop=64, confirm=64),
        targets=[1, 4, 12, 28, 55],
        seed=SEED,
        reference=REFERENCE,
    )


def fold(group):
    return "train" if group == "train" else "development"


def case_path(out, stage, group, name, suffix=".npz"):
    return out / stage / group / Path(name).with_suffix(suffix)


def timing_root(out):
    job = os.environ.get("CASL_ATTRIBUTION_TIMING_ID")
    if job is None:
        return out
    if not job.isdecimal():
        raise ValueError("Invalid Slurm timing allocation")
    return out / "timings" / job


def lock_inputs(output, data, jobs, checkpoint):
    locked = cohort()
    baseline, cfg = archive(jobs, locked)
    prior = jobs / f"casl-flow-handoff-{REFERENCE}"
    source = read_json(prior / "manifest.json")
    if source["cohort"] != locked or source["seed"] != cfg["seed"]:
        raise ValueError("Historical flow baseline and official cohort disagree")
    official = {
        p.relative_to(checkpoint).as_posix(): sha256(p)
        for p in checkpoint.rglob("*")
        if p.is_file()
    }
    if (
        official != source["checkpoint"]
        or Path(source["data"]).resolve() != data.resolve()
    ):
        raise ValueError("Historical official weights or dataset differ")
    files = (
        "manifest.json",
        "handoff.json",
        "handoff.pt",
        "summary.json",
        "complete.json",
    )
    sums = {f: sha256(prior / f) for f in files}
    if (
        sums["summary.json"] != read_json(prior / "complete.json")["summary_sha256"]
        or sums["handoff.pt"] != read_json(prior / "handoff.json")["sha256"]
    ):
        raise ValueError("Historical handoff or evaluation failed verification")
    record = dict(
        protocol=protocol(),
        data=str(data.resolve()),
        official=official,
        source=sums,
        official_seed=cfg["seed"],
        archive=str(baseline),
        revision=(output / "revision.txt").read_text().strip(),
    )
    path = output / "lock.json"
    if path.is_file() and read_json(path) != record:
        raise ValueError("Existing diagnostic output belongs to another experiment")
    if not path.is_file():
        atomic_json(path, record)
    return record, prior


def targets(count, indices):
    return [t for t in indices if 0 < t < count - 1]


def angle_overlap(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return float(np.count_nonzero(a & b) / np.count_nonzero(a | b))


def rank_correlation(a, b):
    a, b = rankdata(a), rankdata(b)
    if not a.std() or not b.std():
        return None
    return float(np.corrcoef(a, b)[0, 1])


def regions(mask, radius=2):
    # A fan has edges. A line at angle 0 is distant from angle 111.
    distance = np.abs(np.arange(len(mask))[:, None] - np.flatnonzero(mask)).min(1)
    return np.stack(
        (distance == 0, (distance > 0) & (distance <= radius), distance > radius)
    )


def region_errors(target, prediction, mask):
    error = np.abs(target - prediction)
    return [float(error[:, r].mean()) if r.any() else None for r in regions(mask)]


def pair_delta(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Missing or invalid paired case observations")
    rng = np.random.default_rng(SEED)
    bootstrap = values[rng.integers(len(values), size=(2000, len(values)))].mean(1)
    return dict(
        mean=float(values.mean()),
        ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        n=len(values),
        positive=int((values > 0).sum()),
    )


def aggregate(rows, key, modes, baseline):
    metrics = tuple(rows[0][key][baseline])
    return {
        mode: {
            metric: pair_delta(
                [r[key][mode][metric] - r[key][baseline][metric] for r in rows]
            )
            for metric in metrics
        }
        for mode in modes
        if mode != baseline
    }


def validation_choice(output, names):
    rows = [
        read_json(case_path(output, "branches", "develop", name, ".json"))
        for name in names
    ]
    scores = {
        m: float(np.mean([r["quality"][m]["psnr"] for r in rows]))
        for m in ("flow_future", *ELIGIBLE)
    }
    winner = max(scores, key=scores.get)  # Baseline wins an exact tie.
    file = output / "selection.json"
    record = dict(
        winner=winner,
        scores=scores,
        criterion="paired development case-average PSNR",
        cases=names,
        receipts={
            n: sha256(case_path(output, "branches", "develop", n, ".json"))
            for n in names
        },
    )
    if file.exists() and read_json(file) != record:
        raise ValueError("Frozen development selection changed")
    if not file.exists():
        atomic_json(file, record)
    return winner


def timing_group(cases):
    keys = ("cold_s", "handoff_wall_s", "stream_wall_s")
    result = {k: statistics([c[k] for c in cases]) for k in keys}
    result["action"] = {
        k: statistics([t for c in cases for t in c["action_s"][k]])
        for k in cases[0]["action_s"]
    }
    result["cases"] = len(cases)
    result["peak_cuda_bytes"] = max(c.get("peak_cuda_bytes", 0) for c in cases)
    result["fixed_probe"] = {
        k: statistics([t for c in cases for t in c["probe_s"][k]])
        for k in cases[0]["probe_s"]
    }
    result["fixed_probe_peak_bytes"] = {
        k: max(c["probe_peak_bytes"][k] for c in cases)
        for k in cases[0]["probe_peak_bytes"]
    }
    return result


def grouped_diagnostics(out, branch, latent, dev_names):
    dev_lat = [
        read_json(case_path(out, "latent", "develop", n, ".json")) for n in dev_names
    ]
    motion = float(np.median([r["motion"] for c in dev_lat for r in c["rows"]]))
    merged = []
    for values, score in zip(latent, branch, strict=True):
        assert values["case"] == score["case"]
        by_mode = {
            k: {r["frame"]: r for r in rows} for k, rows in score["rows"].items()
        }
        merged.append(
            (
                values["case"],
                [
                    (v, {m: by_mode[m][v["target"]] for m in MODES})
                    for v in values["rows"]
                ],
            )
        )
    strata = {}
    for label, keep in (
        ("low_motion", lambda r: r["motion"] <= motion),
        ("high_motion", lambda r: r["motion"] > motion),
        ("early", lambda r: r["t"] <= 4),
        ("middle", lambda r: 4 < r["t"] <= 28),
        ("late", lambda r: r["t"] > 28),
    ):
        found = [
            [
                p["flow_future"]["psnr"] - p["flow_current"]["psnr"]
                for r, p in entries
                if keep(r)
            ]
            for _, entries in merged
        ]
        available = [np.mean(x) for x in found if x]
        strata[label] = dict(
            psnr_future_minus_current=pair_delta(available) if available else None,
            targets=sum(len(x) for x in found),
        )
    assimilation = {}
    for i, label in enumerate(("measured", "near_unmeasured", "other_unmeasured")):
        observed = []
        for _, entries in merged:
            samples = [
                r["assimilation"]["with_measurement"][i]
                - r["assimilation"]["without"][i]
                for r, _ in entries
                if r["assimilation"]["with_measurement"][i] is not None
            ]
            if samples:
                observed.append(np.mean(samples))
        assimilation[label] = pair_delta(observed) if observed else None

    def case_average(getter):
        values = [[getter(r) for r, _ in entries] for _, entries in merged]
        averages = [
            np.mean([x for x in case if x is not None])
            for case in values
            if any(x is not None for x in case)
        ]
        return pair_delta(averages) if averages else None

    reliability = dict(
        rank=case_average(lambda r: r["calibration"]["rank"]),
        seed_action_jaccard=case_average(lambda r: r["seeds"]["jaccard"]),
        seed_rank=case_average(lambda r: r["seeds"]["rank"]),
        within_parent=case_average(lambda r: r["calibration"]["within_parent"]),
        between_parents=case_average(lambda r: r["calibration"]["between_parents"]),
        feature_mean_mae=case_average(lambda r: r["calibration"]["mean_feature_mae"]),
        bins=[
            {
                k: case_average(lambda r: r["calibration"]["bins"][i][k])
                for k in ("spread", "error")
            }
            for i in range(4)
        ],
    )
    return dict(
        motion_cut_from_development=motion,
        temporal_strata=strata,
        assimilation_raw=assimilation,
        particle_diagnostics=reliability,
        mod4={m: case_average(lambda r: r["mod4"][m]) for m in MODES},
        action_jaccard={m: case_average(lambda r: r["overlap"][m]) for m in MODES},
    )


def historical_diagnostics(prior, archive_path):
    """Summarize saved actions/readouts without running an old model again."""

    def geometry(mask):
        if mask.ndim != 2 or mask.shape[1] != 112 or not np.all(mask.sum(1) == 14):
            raise ValueError("Invalid archived acquisition geometry")
        _, angle = np.nonzero(mask[1:])
        return dict(
            mod4_middle=float(np.isin(angle % 4, [1, 2]).mean()),
            repeat_neighbor=float((mask[1:] & mask[:-1]).sum(1).mean()),
            coverage8=float(
                np.mean([mask[i : i + 8].any(0).sum() for i in range(len(mask) - 7)])
            ),
            longest_gap=float(
                np.mean(
                    [np.diff(np.r_[-1, np.flatnonzero(r), 112]).max() - 1 for r in mask]
                )
            ),
        )

    limits = ((0, 1), (1, 2), (2, 5), (5, 16), (16, 32), (32, 64))
    historical = []
    for path in sorted((prior / "case_results/test").glob("*/complete.json")):
        case = read_json(path)
        official = archive_path / "official" / "closed_loop" / Path(case["case"]).stem
        files = (path.parent / "frames.json", official / "frames.json")
        reference = read_json(official / "complete.json")
        if any(
            sha256(f) != v["artifacts"]["frames.json"]
            for f, v in zip(files, (case, reference))
        ):
            raise ValueError("Historical frame-level results changed")
        h, ref = read_json(files[0])["hybrid"], read_json(files[1])
        delta = np.asarray([a["psnr"] - b["psnr"] for a, b in zip(h, ref, strict=True)])
        with np.load(path.parent / "outputs.npz", allow_pickle=False) as saved:
            g = {
                m: geometry(saved[k])
                for m, k in (("hybrid", "mask_hybrid"), ("official", "mask_native"))
            }
        historical.append(
            dict(
                case=case["case"],
                geometry=g,
                psnr={
                    f"{a+1}-{b}": float(delta[a:b].mean())
                    for a, b in limits
                    if len(delta) > a
                },
            )
        )
    if len(historical) != 128:
        raise ValueError("Expected 128 already evaluated test cases")
    return dict(
        cases=historical,
        geometry={
            m: {
                k: float(np.mean([r["geometry"][m][k] for r in historical]))
                for k in historical[0]["geometry"][m]
            }
            for m in ("hybrid", "official")
        },
        psnr_hybrid_minus_official={
            f"{a+1}-{b}": pair_delta(
                [
                    r["psnr"][f"{a+1}-{b}"]
                    for r in historical
                    if f"{a+1}-{b}" in r["psnr"]
                ]
            )
            for a, b in limits
        },
    )


def save_case_pairs(out, branch, closed):
    target = out / "case_pairs.csv"
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "protocol",
                "case",
                "mode",
                "reference",
                *(f"delta_{m}" for m in METRICS),
                "delta_common_unobserved_mae",
            )
        )
        for label, rows, group, base in (
            ("same_history", branch, "quality", "flow_future"),
            ("closed", closed, "quality", "one_frame"),
            ("three_cold_frame_4_plus", closed, "from_fourth", "third_only"),
        ):
            for row in rows:
                for mode, values in row[group].items():
                    if mode == base or (
                        label == "three_cold_frame_4_plus" and mode != "three_history"
                    ):
                        continue
                    writer.writerow(
                        (
                            label,
                            row["case"],
                            mode,
                            base,
                            *(values[m] - row[group][base][m] for m in METRICS),
                            row.get("common_unobserved_delta", {}).get(mode),
                        )
                    )
    tmp.replace(target)


def write_report(out):
    lock = read_json(out / "lock.json")
    groups = lock["protocol"]["groups"]
    choice = read_json(out / "selection.json")
    names = groups["confirm"]
    branch = [
        read_json(case_path(out, "branches", "confirm", n, ".json")) for n in names
    ]
    closed = [
        read_json(case_path(out, "closed_density", "confirm", n, ".json"))
        for n in names
    ]
    latent = [read_json(case_path(out, "latent", "confirm", n, ".json")) for n in names]
    timefiles = timing_root(out)
    timed = [
        read_json(case_path(timefiles, "flow_time", "develop", n, ".json"))
        for n in groups["develop"][:4]
    ]
    official = [
        read_json(case_path(timefiles, "official_time", "develop", n, ".json"))
        for n in groups["develop"][:4]
    ]
    historical = read_json(Path(lock["archive"]).parent / "cohort.json")
    if historical["identity"] != lock["protocol"]["cohort"]:
        raise ValueError("Historical comparison lost its cohort")
    baseline = out.parent / f"casl-flow-handoff-{REFERENCE}" / "summary.json"
    old = read_json(baseline)
    if sha256(baseline) != lock["source"]["summary.json"]:
        raise ValueError("Historical comparison changed")
    result = dict(
        selection=choice,
        casewise_fixed=branch,
        casewise_closed=closed,
        casewise_latent=latent,
        historical_test=old,
        historical_test_diagnostics=historical_diagnostics(
            baseline.parent, Path(lock["archive"])
        ),
        diagnostics=grouped_diagnostics(out, branch, latent, groups["develop"]),
        fixed=aggregate(branch, "quality", MODES, "flow_future"),
        fixed_common_unobserved={
            m: pair_delta([r["common_unobserved_delta"][m] for r in branch])
            for m in MODES
            if m != "flow_future"
        },
        closed=aggregate(
            closed,
            "quality",
            ("selected", "third_only", "three_history", "native_second"),
            "one_frame",
        ),
        history_only=aggregate(closed, "from_fourth", ("three_history",), "third_only"),
        flow_timing=timing_group(timed),
        official_timing={
            m: statistics([t for c in official for t in c[m]["warm_action_s"]])
            for m in ("official50", "coarse4")
        },
        official_timing_per_case=official,
        flow_timing_per_case=timed,
        profile=read_json(timefiles / "profile.json"),
        interpolation_probe=read_json(out / "interpolation_probe.json"),
    )
    atomic_json(out / "summary.json", result)
    save_case_pairs(out, branch, closed)
    lines = [
        "# 流匹配选线速度与效果归因",
        "",
        f"验证集择权选中 `{choice['winner']}`。确认使用锁定的另外 {len(names)} 个验证病例。",
        "128 例历史测试仅用于横比。",
        "",
        "## 动作就绪时间",
        "",
        "| 模式 | 均值 ms | P50 ms | P95 ms |",
        "|---|---:|---:|---:|",
    ]
    times = {**result["flow_timing"]["action"], **result["official_timing"]}
    for name, row in times.items():
        lines.append(
            f"| {name} | {row['mean_s']*1000:.2f} | {row['p50_s']*1000:.2f} | {row['p95_s']*1000:.2f} |"
        )
    segmented = result["profile"]["stages"]
    leaders = sorted(
        (s for s in segmented if s.startswith("velocity_")),
        key=lambda s: segmented[s]["gpu_event_ms"],
        reverse=True,
    )
    if leaders:
        field = sum(segmented[s]["gpu_event_ms"] for s in leaders)
        lines.extend(
            [
                "",
                f"插桩中，两次速度场的 GPU 事件均值合计 {field:.2f} ms。",
                "正式延迟使用无插桩测量。CPU 等待与 GPU 事件有重叠。",
                "",
                "| 速度探针 | 固定输入均值 ms | 显存峰值 MiB |",
                "|---|---:|---:|",
            ]
        )
        for name, row in result["flow_timing"]["fixed_probe"].items():
            peak = result["flow_timing"]["fixed_probe_peak_bytes"][name] / 2**20
            lines.append(f"| {name} | {row['mean_s']*1000:.2f} | {peak:.1f} |")
        lines.append("粒子数与 NFE 会改变算法，速度探针不能单独证明画质等价。")
    lines.extend(
        [
            "",
            "## 固定历史的下一帧配对重建",
            "",
            "| 评分方式 | 相对现行未来槽 ΔPSNR dB | 95% 病例区间 |",
            "|---|---:|---|",
        ]
    )
    for name, values in result["fixed"].items():
        row = values["psnr"]
        lines.append(
            f"| {name} | {row['mean']:+.3f} | {row['ci95'][0]:+.3f} 至 {row['ci95'][1]:+.3f} |"
        )
    lines.extend(
        [
            "",
            "## 自主闭环",
            "",
            "| 分组 | 相对单帧接管 ΔPSNR dB | 95% 病例区间 |",
            "|---|---:|---|",
        ]
    )
    for name, values in result["closed"].items():
        row = values["psnr"]
        lines.append(
            f"| {name} | {row['mean']:+.3f} | {row['ci95'][0]:+.3f} 至 {row['ci95'][1]:+.3f} |"
        )
    split = result["history_only"]["three_history"]["psnr"]
    lines.extend(
        [
            "",
            f"从第 4 帧起，三时刻交接相对仅第 3 时刻交接的 ΔPSNR 为 {split['mean']:+.3f} dB。",
            "两组前三帧掩膜、测量和官方后端相同。启动三帧均执行 500 步，后端计分沿用标准 500/50/50。",
            "群组间影响仍依赖所用编解码器、固定重建后端与此批病例。",
            "",
            "## 观测同化、时间目标与不确定性",
            "",
            "| 区域 | 有观测相对无观测的未投影 MAE 变化 |",
            "|---|---:|",
        ]
    )
    diag = result["diagnostics"]
    for name, row in diag["assimilation_raw"].items():
        lines.append(
            f"| {name} | {row['mean']:+.5f} |" if row else f"| {name} | 无样本 |"
        )
    lines.extend(
        ["", "| 分层 | 未来槽相对当前槽 ΔPSNR dB | 目标帧数 |", "|---|---:|---:|"]
    )
    for name, row in diag["temporal_strata"].items():
        delta = row["psnr_future_minus_current"]
        lines.append(
            f"| {name} | {delta['mean']:+.3f} | {row['targets']} |"
            if delta
            else f"| {name} | 无样本 | 0 |"
        )
    rd = diag["particle_diagnostics"]
    rank = f"{rd['rank']['mean']:+.3f}" if rd["rank"] else "不可估"
    lines.extend(
        [
            "",
            f"分歧与下一帧实际特征误差的病例平均秩相关为 {rank}，"
            f"换噪声种子后的动作 Jaccard 为 {rd['seed_action_jaccard']['mean']:.3f}。",
            "这两项和同一后端的重建结果共同决定选线解释。逐病例记录含四个分歧分箱、父内外差异和角度偏好。",
            "同一后验的评分比较可以区分部分打分效应。离线像素熵分支同时受冻结解码器影响。",
        ]
    )
    old_trace = result["historical_test_diagnostics"]
    if old_trace:
        lines.extend(
            [
                "",
                "## 历史验证线索",
                "",
                "| 方式 | 暖帧 mod 4＝1/2 | 相邻重复线 | 8 帧覆盖角度 | 单帧最长空档 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for mode, g in old_trace["geometry"].items():
            lines.append(
                f"| {mode} | {g['mod4_middle']:.2%} | {g['repeat_neighbor']:.2f} | "
                f"{g['coverage8']:.2f} | {g['longest_gap']:.2f} |"
            )
        lines.append(
            "分帧 PSNR 差值来自既有结果。角度偏好与重建差距的因果关联以新配对分支为准。"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    atomic_json(
        out / "complete.json",
        {
            "lock": digest(lock),
            "summary_sha256": sha256(out / "summary.json"),
            "report_sha256": sha256(out / "report.md"),
            "case_pairs_sha256": sha256(out / "case_pairs.csv"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    write_report(parser.parse_args().output)
