import numpy as np
import pytest
from cognitive_ultrasound.paired500 import cohort, assess, ARMS, READS, summaries
from cognitive_ultrasound.coupled_run import prepare, score
from cognitive_ultrasound.paired500_report import interval_summary, contrasts


def test_cohort():
    names = [str(i) for i in range(500)]
    lengths = [28, 44, 50, 51, 53] + [177] * 494
    lengths.append(88167 - sum(lengths))
    c = dict(
        groups=dict(test=names, train=["train"]),
        cold_job=1918945,
        files={n: dict(count=k) for n, k in zip(names, lengths)},
    )
    assert sum(cohort(c, dict(cases=["val"])).values()) == 31906
    with pytest.raises(ValueError):
        cohort(c, dict(cases=["0"]))


def example(n):
    g = np.random.default_rng(421)
    y = g.uniform(-1, 1, (n, 112, 112, 1)).astype("f")
    masks = np.arange(112)[None] % 8 == np.arange(n)[:, None] % 8
    a = dict(
        obs=masks[:, None] * y[..., 0],
        mask=masks,
        mean=y[:, ::2, :, 0],
        sd=np.ones((n, 56, 112), "f"),
        prior=y[:, None, 1::2, :, 0],
    )
    old = g.normal(size=(2, 112, 112, 3)).astype("f")
    return a, old, y


def test_seq16_is_plain():
    a, old, y = example(6)
    for tag in ("seq16", "seq4", "seq8", "official"):
        args = prepare(a, 2, old, 0, tag, [], None)
        assert args[2] is old and not args[-1].any()
    for tag in ("mean16", "prior16"):
        args = prepare(a, 2, old, 0, tag, [], None)
        assert not np.array_equal(args[2], old)
        assert np.array_equal(args[2][..., :2], old[..., :2])
    assert len(ARMS) == 13


@pytest.mark.parametrize("n", [28, 44, 50, 51, 53, 64])
def test_readouts(n):
    a, old, y = example(n)
    images = np.stack([np.roll(y[..., 0], lag, axis=0) for lag in (2, 1, 0)], -1)
    q = summaries(images, a, y)
    for tag, (lag, fuse) in READS.items():
        assert q[tag]["targets"] == n - 1 - lag
        assert q["aligned_" + tag]["targets"] == n - 3
        assert q[tag]["mae"] < 1e-6
    if n == 28:
        for tag, (lag, fuse) in READS.items():
            ref = score(images, a, y, lag, fuse)
            for metric in ("mae", "temporal", "ssim", "psnr"):
                assert np.isclose(ref[metric], q[tag][metric])


class Backend:
    compilation = {}

    def keys(self, seed):
        return np.zeros((63, 2))

    def transition(self, h):
        return h[-1][..., 0]

    def run(self, k, args, batch):
        obs, mask, x, key, anchor, amount = args
        return 0.94 * x + 0.06 * obs[None]


def test_all_and_paired():
    a, old, y = example(28)
    scores, timing = assess(
        Backend(),
        a,
        dict(
            resume_seed=1,
            resume_posterior_samples=old,
            mask=a["mask"][0],
            measurement=a["obs"][0, ..., None],
        ),
        y,
    )
    assert timing["seq16"]["steps"] == 16 and len(scores) == 13
    item = dict(scores=scores)
    diff = contrasts(item)
    assert np.allclose(
        diff["now/interaction_mean_16_4"],
        diff["now/mean16-seq16"] - diff["now/mean4-seq4"],
    )
    stats = interval_summary([item, item])
    assert stats["now/mean4-prior4"]["psnr"]["n"] == 2
    assert np.allclose(
        diff["aligned/seq4/extra_fusion_vs_official1"],
        diff["aligned/seq4/fuse1-now"] - diff["aligned/official/fuse1-now"],
    )


def test_historical_identity(tmp_path):
    from cognitive_ultrasound.paired500 import (
        check_history,
        WEIGHT,
        commit_array,
        artifact,
        atomic_json,
    )
    from cognitive_ultrasound.provenance import sha256

    a, _, y = example(28)
    n = "x.hdf5"
    file = artifact(tmp_path, "acquired", "test-2nfe", n)
    commit_array(
        file,
        dict(measurement=a["obs"][..., None], mask=a["mask"], seed=np.array(12)),
        case=n,
        steps=2,
        checkpoint=WEIGHT,
    )
    atomic_json(
        artifact(tmp_path, "replay", "test-2nfe", n, ".json"),
        dict(acquired_sha=sha256(file)),
    )
    assert check_history(tmp_path, n, 28, a, y[..., 0], 12) == sha256(file)
    a["mask"][1] = a["mask"][2]
    with pytest.raises(ValueError):
        check_history(tmp_path, n, 28, a, y[..., 0], 12)


def test_report(tmp_path, monkeypatch):
    from cognitive_ultrasound import paired500_report as report
    from cognitive_ultrasound.paired500 import atomic_json, digest

    names = [str(i) for i in range(500)]
    lengths = [28, 44, 50, 51, 53] + [64] * 495
    lock = dict(cases=names, lengths=dict(zip(names, lengths)))
    atomic_json(tmp_path / "model_run.json", lock)
    atomic_json(tmp_path / "pilot.json", {})
    sha = digest(lock)

    def read(path):
        if path.parent.name != "cases":
            import json

            return json.loads(path.read_text(encoding="utf8"))
        n = path.stem
        size = lock["lengths"][n]
        one = {
            p
            + k: dict(
                targets=size - 1 - (2 if p else lag),
                mae=0.1,
                temporal=0.1,
                ssim=0.8,
                psnr=26.0,
            )
            for p in ("", "aligned_")
            for k, (lag, _) in READS.items()
        }
        return dict(
            case=n,
            frames=size,
            scores={k: one for k in ARMS},
            fm=dict(
                lock=sha, forecast_s=0.2, total_s=0.5, cold="a", history="b", sha256="c"
            ),
            timing={k: dict(ms=10.0, wall_s=1.0) for k in ARMS},
            seconds=20.0,
            action_ms=7.0,
            action_s=0.4,
            cold_s=1.0,
        )

    monkeypatch.setattr(report, "read_json", read)
    report.main(tmp_path)
    assert (tmp_path / "analysis.tar.gz").is_file()
