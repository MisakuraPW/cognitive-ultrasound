"""Case-weighted paired summaries for both frozen studies."""

import sys, base64
from pathlib import Path
import numpy as np
from .predict_report import interval, table
from .preparation.common import read_json, atomic_json, digest
from .student_protocol import report_bundle


def stats(rows):
    out = {}
    for key in rows[0]:
        x = [r[key] for r in rows if r[key] is not None]
        if not x or not isinstance(x[0], (float, int)):
            continue
        out[key] = dict(
            **interval(x),
            p05=float(np.quantile(x, 0.05)),
            p95=float(np.quantile(x, 0.95)),
            positive=float(np.mean(np.asarray(x) > 0)),
            negative=float(np.mean(np.asarray(x) < 0)),
        )
    return out


def main(out, kind):
    import matplotlib.pyplot as plt

    lock = read_json(out / "model_run.json")
    rows = [read_json(out / "cases" / (n + ".json")) for n in lock["cases"]]
    if any(
        r["lock"] != digest(lock) or r["case"] != n for n, r in zip(lock["cases"], rows)
    ):
        raise ValueError("Mixed run")
    flat = [
        dict(case=r["case"], frames=r["frames"], arm=k, **q)
        for r in rows
        for k, q in r["metrics"].items()
    ]
    table(out / "cases.csv", flat)
    summary = {
        key: stats([r["metrics"][key] for r in rows]) for key in rows[0]["metrics"]
    }
    files = [
        "cases.csv",
        "summary.json",
        "report.html",
        "signals.png",
        "model_run.json",
    ]
    policy = kind == "policy"
    title = "预测式选线与角度覆盖" if policy else "固定采集下的流匹配与扩散重建"
    html = f"<!doctype html><meta charset=utf-8><title>{title}</title><style>body{{max-width:1200px;margin:auto;padding:36px;color:#163748;font:16px/1.7 sans-serif}}td,th{{padding:6px;border-bottom:1px solid #ccd;text-align:right}}img{{width:100%}}</style><h1>{title}</h1><p>原验证折探索，{len(rows)} 例等权。差值按病例配对，方括号为病例 bootstrap 95% 区间。未做多重校正。</p>"
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    if policy:
        keys = [
            "direct4",
            "blind16",
            "max_gap",
            "overlap2",
            "delta_mae",
            "delta_crps",
            "delta_temporal",
            "ms",
        ]
        x, y = "blind16", "delta_crps"
        html += "<p>每帧 14 线。差值对照当前策略 F0，按两组共同未测区计算。盲区为 16 帧内连邻列也未采到的列数。覆盖和概率误差分别判断，不评价重建。</p>"
    else:
        keys = ["steps", "psnr", "ssim", "mae", "temporal", "delta_psnr", "ms", "wait"]
        x, y = "ms", "psnr"
        html += "<p>固定 F0 真实采集掩膜。差值对照同等待下的 50 步。ms 为暖帧后端均摊时间，批量吞吐与单帧延迟分开解读。wait 以帧计。详见作业协议。</p>"

    def fmt(q):
        return "%.5f [%.5f, %.5f]" % (q["mean"], *q["ci95"])

    html += (
        "<table><tr><th>条件</th>"
        + "".join("<th>" + k + "</th>" for k in keys)
        + "</tr>"
    )
    for tag, group in summary.items():
        a = group[x]["mean"]
        b = group[y]["mean"]
        ax.scatter(a, b)
        ax.annotate(tag, (a, b), xytext=(3, 4), textcoords="offset points", fontsize=8)
        html += (
            "<tr><td>"
            + tag
            + "</td>"
            + "".join(
                "<td>"
                + (
                    fmt(group[k])
                    if k.startswith("delta")
                    else "%.5f" % group[k]["mean"]
                )
                + "</td>"
                for k in keys
            )
            + "</tr>"
        )
    ax.set(xlabel=x, ylabel=y)
    ax.grid(alpha=0.15)
    ax.margins(0.15)
    fig.savefig(out / "signals.png", dpi=160)
    html += (
        '</table><img src="data:image/png;base64,'
        + base64.b64encode((out / "signals.png").read_bytes()).decode()
        + '">'
    )
    if policy:
        swaps = [s for r in rows for s in r["swaps"]]
        table(out / "swaps.csv", swaps)
        files.append("swaps.csv")
        html += "<h2>第 14 线交换</h2><p>先在病例内平均。下列正值表示相对当前分歧选线的 CRPS 改善。固定后续为轮转采样，自主反馈也排除共同留出列。</p>"
        for k, mode, h in sorted(set((s["k"], s["mode"], s["lag"]) for s in swaps)):
            sub = [s for s in swaps if (s["k"], s["mode"], s["lag"]) == (k, mode, h)]
            case = []
            for n in sorted(set(r["case"] for r in sub)):
                q = stats([s for s in sub if s["case"] == n])
                case.append({a: v["mean"] for a, v in q.items()})
            group = stats(case)
            summary[f"swap{k}_{mode}_{h}"] = group
            html += f'<p>K={k} {mode} +{h}　预测分歧 {fmt(group["forecast_minus_current"])}　模拟收益 {fmt(group["expected_minus_current"])}</p>'
    else:
        files.extend(["pilot.json", "protocol.md","calibration.json"])
        html += "<pre>" + (out / "protocol.md").read_text(encoding="utf8") + "</pre>"
    table(
        out / "timing.csv",
        [
            dict(case=r["case"], seconds=r["seconds"], **r.get("timing", {}))
            for r in rows
        ],
    )
    files.append("timing.csv")
    atomic_json(out / "summary.json", summary)
    (out / "report.html").write_text(html, encoding="utf8")
    report_bundle(out, files)
    atomic_json(out / "complete.json", read_json(out / "analysis_receipt.json"))
    print("FROZEN_REPORT_OK", kind, len(rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
