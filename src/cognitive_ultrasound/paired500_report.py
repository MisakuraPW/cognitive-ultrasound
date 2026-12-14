"""Paired inference only. All contrasts are predeclared; test cannot choose weights."""

import sys, shutil
from pathlib import Path
from time import perf_counter
import numpy as np
from .paired500 import ARMS, READS, SCORES
from .preparation.common import read_json, atomic_json, digest
from .student_protocol import report_bundle
from .predict_report import table


def contrasts(row):
    scores = row["scores"]
    out = {}

    def vector(arm, view):
        return np.array([scores[arm][view][m] for m in SCORES], float)

    pairs = [(tag, "official") for tag in ARMS if tag != "official"]
    for step in (4, 8, 16):
        pairs.extend(
            [
                (a + str(step), b + str(step))
                for a, b in (("mean", "seq"), ("prior", "seq"), ("mean", "prior"))
            ]
        )
    pairs.extend([("retain", "retain_flat"), ("retain", "mean4"), ("vivit", "seq4")])
    for view in READS:
        for a, b in pairs:
            out[view + "/" + a + "-" + b] = vector(a, view) - vector(b, view)
        for method in ("mean", "prior"):
            for high, low in ((16, 4), (8, 4), (16, 8)):
                out[f"{view}/interaction_{method}_{high}_{low}"] = (
                    out[f"{view}/{method}{high}-seq{high}"]
                    - out[f"{view}/{method}{low}-seq{low}"]
                )
    for arm in ARMS:
        for view in ("late1", "late2", "fuse1", "fuse2"):
            out[f"aligned/{arm}/{view}-now"] = vector(arm, "aligned_" + view) - vector(
                arm, "aligned_now"
            )
        for lag in ("1", "2"):
            out[f"aligned/{arm}/fusion_minus_late{lag}"] = vector(
                arm, "aligned_fuse" + lag
            ) - vector(arm, "aligned_late" + lag)
            if arm != "official":
                out[f"aligned/{arm}/extra_fusion_vs_official{lag}"] = (
                    out[f"aligned/{arm}/fuse{lag}-now"]
                    - out[f"aligned/official/fuse{lag}-now"]
                )
    return out


def interval_summary(rows):
    diff = [contrasts(r) for r in rows]
    labels = list(diff[0])
    n = len(rows)
    values = np.array([[d[key] for key in labels] for d in diff])
    if not np.isfinite(values).all():
        raise ValueError("Missing paired result")
    weights = (
        np.random.default_rng(4071).multinomial(n, np.full(n, 1 / n), size=2000) / n
    )
    boot = (weights @ values.reshape(n, -1)).reshape(2000, len(labels), len(SCORES))
    lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
    result = {}
    for i, key in enumerate(labels):
        result[key] = {}
        for j, m in enumerate(SCORES):
            x = values[:, i, j]
            positive = x if m in ("psnr", "ssim") else -x
            r = dict(
                mean=x.mean(),
                lo=lower[i, j],
                hi=upper[i, j],
                wins=int((positive > 0).sum()),
                ties=int((positive == 0).sum()),
                n=n,
                p05=np.quantile(x, 0.05),
                p95=np.quantile(x, 0.95),
                worst=float(x[np.argmin(positive)]),
            )
            if m == "ssim" and "interaction" not in key and "extra_fusion" not in key:
                r.update(
                    above_margin=int((x >= -0.002).sum()),
                    lower_clears_margin=bool(lower[i, j] >= -0.002),
                )
            result[key][m] = r
    return result


def main(out):
    start = perf_counter()
    lock = read_json(out / "model_run.json")
    rows = []
    flat = []
    timings = []
    for n in lock["cases"]:
        r = read_json(out / "cases" / (n + ".json"))
        if (
            n != r["case"]
            or r["fm"]["lock"] != digest(lock)
            or r["frames"] != lock["lengths"][n]
            or set(r["scores"]) != set(ARMS)
        ):
            raise ValueError(n)
        rows.append(r)
        for tag in ARMS:
            for view, q in r["scores"][tag].items():
                lag = 2 if view.startswith("aligned_") else READS[view][0]
                if q["targets"] != r["frames"] - 1 - lag:
                    raise ValueError("Target mismatch")
                flat.append(dict(case=n, arm=tag, readout=view, lines=14, **q))
            timings.append(
                dict(case=n, arm=tag, frames=r["frames"], **r["timing"][tag])
            )
    if len(rows) != 500 or sum(r["frames"] for r in rows) != 31906:
        raise ValueError("Incomplete evaluation")
    table(out / "cases.csv", flat)
    table(out / "backend.csv", timings)
    table(
        out / "timing.csv",
        [
            dict(
                case=r["case"],
                frames=r["frames"],
                cold_historical_s=r["cold_s"],
                fm_action_ms=r["action_ms"],
                fm_action_s=r["action_s"],
                prediction_s=r["fm"]["forecast_s"],
                fm_total_s=r["fm"]["total_s"],
                all_arms_s=r["seconds"],
                cold_sha=r["fm"]["cold"],
                archive_sha=r["fm"]["history"],
                cache_sha=r["fm"]["sha256"],
            )
            for r in rows
        ],
    )
    diffs = interval_summary(rows)
    table(
        out / "paired.csv",
        [dict(pair=k, metric=m, **q) for k, v in diffs.items() for m, q in v.items()],
    )
    avg = {
        k: {
            v: {m: float(np.mean([r["scores"][k][v][m] for r in rows])) for m in SCORES}
            for v in rows[0]["scores"][k]
        }
        for k in ARMS
    }
    timing = {
        k: dict(
            ms=np.mean([r["timing"][k]["ms"] for r in rows]),
            backend_sum_s=sum(r["timing"][k]["wall_s"] for r in rows),
            frame_weighted_ms=sum(
                r["timing"][k]["ms"] * (r["frames"] - 1) for r in rows
            )
            / 31406,
        )
        for k in ARMS
    }
    costs = dict(
        fm_action_ms=np.mean([r["action_ms"] for r in rows]),
        forecast_ms=1000 * sum(r["fm"]["forecast_s"] for r in rows) / 31406,
        case_work_s=sum(r["seconds"] + r["fm"]["total_s"] for r in rows),
        report_s=perf_counter() - start,
    )
    segments = []
    for f in sorted((out / "segments").glob("*.tsv")):
        lines = f.read_text().splitlines()
        begin = int(lines[0].split()[1])
        if len(lines) > 1:
            finish = int(lines[1].split()[1])
        else:
            import time

            finish = int(time.time())
        segments.append((begin, finish))
    costs["segment_wall_to_summary_s"] = sum(b - a for a, b in segments)
    atomic_json(
        out / "summary.json",
        dict(metrics=avg, paired=diffs, backend=timing, cost=costs),
    )
    html = """<!doctype html><meta charset=utf-8><title>500 例固定轨迹评测</title>
    <style>body{font:16px/1.6 sans-serif;color:#183650;max-width:1160px;margin:32px auto}td,th{padding:5px 10px;border-bottom:1px solid #ccc;text-align:right}h2{color:#007a70}</style>
    <h1>固定 F0 采集下的扩散重建</h1><p>官方测试折曾用于历史报告。500 例等权，31,406 个暖帧。越低越好的指标包括未测 MAE、时序误差和时间。参照均使用相同 F0 选线。</p>
    <h2>即时读出</h2><table><tr><th>版本</th><th>PSNR</th><th>SSIM</th><th>未测 MAE</th><th>时序误差</th><th>后端 ms</th></tr>"""
    for k in ARMS:
        html += (
            f"<tr><td>{k}</td>"
            + "".join(f"<td>{avg[k]['now'][m]:.5f}</td>" for m in SCORES)
            + f"<td>{timing[k]['ms']:.2f}</td></tr>"
        )
    html += f"</table><p>采集动作 {costs['fm_action_ms']:.2f} ms，预测额外 {costs['forecast_ms']:.2f} ms。至汇总阶段合计 {costs['segment_wall_to_summary_s']/3600:.2f} 卡时。</p>"
    for view in READS:
        html += f"<h2>{view} · 配对差与病例置信区间</h2><table><tr><th>差值</th><th>PSNR 差 [95%]</th><th>PSNR 胜例</th><th>SSIM 差 [95%]</th><th>未采 MAE 差</th></tr>"
        for key, d in diffs.items():
            if not key.startswith(view + "/"):
                continue

            def cell(m):
                q = d[m]
                return f"{q['mean']:.5f} [{q['lo']:.5f}, {q['hi']:.5f}]"

            html += f"<tr><td>{key.split('/')[1]}</td><td>{cell('psnr')}</td><td>{d['psnr']['wins']}</td><td>{cell('ssim')}</td><td>{d['mae']['mean']:.5f}</td></tr>"
        html += "</table>"
    html += "<p>跨等待和融合额外贡献见 paired.csv 的 aligned 部分。来源为本次作业、model_run.json 及逐例收据。区间未经多重比较校正。</p>"
    (out / "report.html").write_text(html, encoding="utf8")
    shutil.copyfile("docs/seu_paired500.md", out / "protocol.md")
    report_bundle(
        out,
        [
            "report.html",
            "protocol.md",
            "summary.json",
            "cases.csv",
            "backend.csv",
            "timing.csv",
            "model_run.json",
            "pilot.json",
            "paired.csv",
        ],
    )
    atomic_json(out / "complete.json", read_json(out / "analysis_receipt.json"))
    print("PAIRED_500_OK", costs, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
