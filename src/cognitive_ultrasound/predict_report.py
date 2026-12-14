"""Case-weighted, descriptive evidence only. No fitting in this module."""

import base64, csv, sys
from pathlib import Path
import numpy as np
from .student_protocol import committed, report_bundle
from .preparation.common import read_json, atomic_json, digest, atomic_npz
from .provenance import sha256


def interval(x):
    v = np.asarray(x, float)
    if not np.isfinite(v).all() or not len(v):
        raise ValueError("Invalid case metrics")
    pick = np.random.default_rng(4071).integers(len(v), size=(2000, len(v)))
    return dict(
        n=len(v),
        mean=float(v.mean()),
        ci95=np.quantile(v[pick].mean(1), [0.025, 0.975]).tolist(),
    )


def table(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fields)
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    groups = {}
    contrasts = {}
    flat = []
    for row in rows:
        for arm, q in row["metrics"].items():
            flat.append(dict(case=row["case"], frames=row["frames"], arm=arm, **q))
            groups.setdefault(arm, []).append(q)
    overall = {
        k: {m: interval([r[m] for r in q]) for m in q[0]} for k, q in groups.items()
    }
    pairs = [
        ("f1", "f0"),
        ("f2", "f0"),
        ("f1_fixed", "f0"),
        ("f2_fixed", "f0"),
        ("predict", "f0"),
        ("common_future", "common_base"),
    ]
    pairs += [
        ("h%d_flow" % h, "h%d_%s" % (h, s))
        for h in (1, 2, 4, 8)
        for s in ("linear", "persist")
    ]
    pairs += [
        (k, "euler2_k4")
        for k in (
            "heun2",
            "center",
            "relative",
            "euler1",
            "k2",
            "k8",
            "k16",
            "k32",
            "alt_seed",
            "euler16",
        )
    ]
    pairs.append(("heun4", "euler4"))
    for a, b in pairs:
        sub = [r["metrics"] for r in rows if a in r["metrics"]]
        if not sub:
            continue
        contrasts[a + "-" + b] = {
            m: interval([x[a][m] - x[b][m] for x in sub])
            for m in sub[0][a]
            if m in sub[0][b]
        }
    for arm in ("f0", "f2"):
        per_case = []
        for r in rows:
            swaps = [s for s in r["swaps"] if s["arm"] == arm]
            if not swaps:
                continue
            qs = {
                k: np.mean([s[k] for s in swaps])
                for k in ("current", "forecast", "reference", "oracle")
            }
            qs["forecast-current"] = qs["forecast"] - qs["current"]
            repeat = [s["repeat_delta"] for s in swaps if s["repeat_delta"] is not None]
            if repeat:
                qs["repeat_delta"] = np.mean(repeat)
            per_case.append(qs)
        if per_case:
            contrasts["exchange_" + arm] = {
                k: interval([q[k] for q in per_case if k in q]) for k in per_case[0]
            }
    return overall, contrasts, flat


def maps(out, names):
    sums = {}
    for n in names:
        with np.load(out / "trace" / (n + ".npz")) as f:
            for key in f.files:
                if key.startswith(("f0_", "f2_")):
                    sums[key] = sums.get(key, 0) + f[key]
    bins = []
    for k, value in list(sums.items()):
        if k.endswith("_count"):
            continue
        count = sums[k[:2] + "_count"]
        if count.trace() != 0:
            raise ValueError("A candidate angle leaked into held targets")
        sums[k] = np.divide(
            value, count, out=np.full_like(value, np.nan), where=count > 0
        )
        for lag in range(1, 112):
            idx = np.abs(np.arange(112)[:, None] - np.arange(112)) == lag
            n = int(count[idx].sum())
            bins.append(
                dict(
                    statistic=k,
                    distance=lag,
                    support=n,
                    value=value[idx].sum() / n if n else None,
                )
            )
    atomic_npz(out / "influence.npz", **sums)
    table(out / "by_distance.csv", bins)
    return sums


def draw(out, stats, matrix):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), layout="constrained")
    for arm, col in zip(
        ("persist", "linear", "flow"), ("#617385", "#CE7239", "#107671")
    ):
        for ax, metric in zip(axes[0], ("crps", "risk_rank")):
            h = [1, 2, 4, 8]
            qs = [stats[f"h{i}_{arm}"][metric] for i in h]
            ax.plot(h, [q["mean"] for q in qs], "o-", label=arm, color=col)
            ax.fill_between(
                h, *np.asarray([q["ci95"] for q in qs]).T, alpha=0.12, color=col
            )
            ax.set(xticks=h, xlabel="Lead (frames)")
    axes[0, 0].set_title("Forecast CRPS  /  lower is better")
    axes[0, 1].set_title("Rank correlation with persistence error")
    axes[0, 0].legend(frameon=False)
    mats = [matrix[a + "_crps_gain"] for a in ("f0", "f2")]
    lim = max(np.nanmax(abs(m)) for m in mats) or 1e-9
    for a, arm, mat in zip(axes[1], ("F0", "F2"), mats):
        im = a.imshow(mat, vmin=-lim, vmax=lim, cmap="BrBG", origin="lower")
        a.set(
            title=arm + "  /  CRPS gain vs mean swap",
            xlabel="Held-out angle",
            ylabel="Candidate angle",
            facecolor="#ddd",
        )
    fig.colorbar(im, ax=axes[1], shrink=0.78)
    fig.savefig(out / "signals.png", dpi=170)
    plt.close(fig)


def main(out):
    lock = read_json(out / "model_run.json")
    sel = read_json(out / "selected.json")
    run = digest([lock, sel])
    done = read_json(out / "evaluated.json")
    if done["run"] != run or done["cases"] != len(lock["evaluation"]):
        raise ValueError("Incomplete study")
    rows = []
    for n in lock["evaluation"]:
        trace = out / "trace" / (n + ".npz")
        row = read_json(out / "evaluation" / (n + ".json"))
        if (
            row["case"] != n
            or row["run"] != run
            or not committed(trace)
            or row["sha"] != sha256(trace)
        ):
            raise ValueError("Trace identity changed")
        rows.append(row)
    stats, diffs, flat = summarize(rows)
    table(out / "cases.csv", flat)
    table(
        out / "timing.csv",
        [dict(case=r["case"], wall=r["wall_s"], **r["times"]) for r in rows],
    )
    table(out / "swaps.csv", [s for r in rows for s in r["swaps"]])
    matrix = maps(out, lock["intervention"])
    draw(out, stats, matrix)
    curve = read_json(out / "curve.json")
    times = dict(
        cache_s=sum(read_json(p)["seconds"] for p in (out / "frozen").glob("*.json")),
        train_s=sum(r["train_s"] for r in curve),
        dev_s=sum(r["dev_s"] for r in curve),
        evaluation_s=sum(r["wall_s"] for r in rows),
        **done,
    )
    atomic_json(out / "summary.json", dict(metrics=stats, paired=diffs, cost=times))

    def fmt(x):
        return "%.5f [%.5f, %.5f]" % (x["mean"], *x["ci95"])

    data = base64.b64encode((out / "signals.png").read_bytes()).decode()
    html = """<!doctype html><meta charset=utf-8><title>预测式主动感知</title><style>body{max-width:990px;margin:auto;padding:36px;color:#17344a;font:16px/1.85 sans-serif}td,th{padding:6px 14px;border-bottom:1px solid #ccdada;text-align:right}h2{color:#127571}img{width:100%}</style>
    <h1>预测式主动感知 · 无扩散重建探索</h1><p>固定 14 条线，原验证名单前 32 例按下一帧 CRPS 择权，后 68 例完整评价。两组都曾用于旧学生择权。P2、P3 和 P5 使用后组前 8 例。区间按病例配对重采样，不对多项比较校正。</p>"""
    html += "<h2>状态估计与预报</h2><table><tr><th>条件</th><th>未测 MAE</th><th>CRPS</th><th>极差覆盖</th><th>极差宽度</th><th>动作 ms</th></tr>"
    for k in ("f0", "f1_fixed", "f2_fixed", "f1", "f2", "predict"):
        html += (
            "<tr><td>"
            + k
            + "</td>"
            + "".join(
                "<td>%.5f</td>" % stats[k][m]["mean"] if m in stats[k] else "<td>—</td>"
                for m in ("mae", "crps", "coverage", "width", "action_ms")
            )
            + "</tr>"
        )
    html += "</table><p>fixed 沿 F0 固定观测，其他条件自主采集。所有状态均在深度相邻两行取均值的 56×112 网格评价。动作耗时为驻留显存的测量可用至下一掩膜回到 CPU，含预测。粒子极差的覆盖率需结合宽度和粒子数理解。</p>"
    html += "<h2>预测风险与真实干预</h2>"
    for key, m in [
        ("h1_flow-h1_persist", "crps"),
        ("h1_flow-h1_persist", "risk_rank"),
        ("common_future-common_base", "crps"),
        ("common_future-common_base", "next_risk"),
        ("exchange_f0", "forecast-current"),
        ("exchange_f2", "forecast-current"),
    ]:
        html += f"<p>{key} · {m}　{fmt(diffs[key][m])}</p>"
    html += f'<img src="data:image/png;base64,{data}">'
    html += """<p>风险排序以同一个沿用中心的未来误差为目标，相关越高越好。其他差值为预测减当前，误差越低越好。交换图对比同一前态、同一噪声下所有合法第 14 线的平均表现，正值为改善，灰格无支持。分歧收缩、状态移动和真实误差收益分别保存，不能相互替代。oracle 只作离线参照。结果不支持对最终 CASL 画质作推断。</p><h2>数值敏感性</h2>"""
    for k in (
        "k2",
        "euler2_k4",
        "k8",
        "k16",
        "k32",
        "euler1",
        "heun2",
        "euler4",
        "heun4",
        "euler16",
        "center",
        "relative",
    ):
        html += f'<p>{k}　经验 CRPS {stats[k]["crps"]["mean"]:.5f}　去自配对 CRPS {stats[k]["fair_crps"]["mean"]:.5f}　相对 16 步中心 RMS {stats[k]["center_rms16"]["mean"]:.5f}</p>'
    html += "<p>有限样本校正仅为敏感性读数，粒子相关时无独立无偏保证。来源为本作业 model_run.json、cases.csv、swaps.csv 和 summary.json。</p>"
    (out / "report.html").write_text(html, encoding="utf8")
    report_bundle(
        out,
        [
            "report.html",
            "signals.png",
            "summary.json",
            "model_run.json",
            "cases.csv",
            "swaps.csv",
            "timing.csv",
            "influence.npz",
            "by_distance.csv",
            "curve.json",
            "selected.json",
        ],
    )
    atomic_json(out / "complete.json", read_json(out / "analysis_receipt.json"))
    print("PREDICTIVE_BELIEF_OK", sel, times)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
