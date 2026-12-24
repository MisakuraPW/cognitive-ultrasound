"""Test once after checkpoint selection. Preserve the sparse-stream-v1 time boundary."""
import hashlib
import json
import time

import numpy as np
import torch

from .native_belief import Belief, all_actions, jump, low, mask_of, reveal, rng_noise
from .native_train import batch_data, frame_data, table, BATCH
from .preparation.common import atomic_json
from .rb_dual_time import samples, summarize
from .rb_testbank import evaluate


def copy_state(dst, src):
    for a, b in zip(dst, src, strict=True):
        a.copy_(b)


class Live:
    """One available observation at a time. No dense truth in the online interface."""
    @torch.no_grad()
    def __init__(self, model, policy, d, graph):
        self.model, self.policy, self.d = model, policy, d
        self.use_graph = graph
        self.y = torch.zeros(1, 112, 112, device=d)
        self.mask = mask_of(jump(0, 1, d))
        self.eps = torch.zeros(1, 4, 2, 56, 112, device=d)
        b, s, *_ = model.receive(self.y, self.mask, None, None, self.eps, 0)
        self.b = Belief(*(z.clone() for z in b))
        self.s = type(s)(*(z.clone() for z in s))
        self.t = None
        if graph:
            self.capture()

    def update(self, delayed):
        # New blocks are reset at plan() before making a decision.
        b, s, late, _, _ = self.model.receive(self.y, self.mask, self.b, self.s, self.eps, 2, delayed)
        copy_state(self.b, b)
        copy_state(self.s, s)
        return late

    def capture(self):
        d = self.d
        stream = torch.cuda.Stream(device=d)
        stream.wait_stream(torch.cuda.current_stream(d))
        self.graphs = {}
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.policy.plan(self.b, 1)
                self.update(False)
                self.update(True)
            self.choose = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.choose, stream=stream):
                self.proposal = self.policy.plan(self.b, 1)
            for delayed in (False, True):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    result = self.update(delayed)
                self.graphs[delayed] = (g, result)
        torch.cuda.current_stream(d).wait_stream(stream)

    def reset(self, name, delayed=False):
        seed = int(hashlib.sha256(("native-811/" + name).encode()).hexdigest()[:14], 16)
        self.rng = torch.Generator(device=self.d).manual_seed(seed)
        self.t, self.pending, self.delayed = 0, None, delayed

    @torch.no_grad()
    def plan(self):
        if self.t is None or self.pending is not None:
            raise RuntimeError("reset or receive first")
        if self.t % 8 == 0:
            self.b.seen.zero_()
        if self.t and self.adaptive:
            if self.use_graph:
                self.choose.replay()
                phase = self.proposal
            else:
                phase = self.policy.plan(self.b, self.t)
        else:
            phase = jump(self.t, 1, self.d)
        self.mask.copy_(mask_of(phase))
        self.pending = self.mask[0].cpu().nonzero().flatten()
        if len(self.pending) != 14:
            raise ValueError("budget")
        return self.pending.clone()

    @torch.no_grad()
    def receive(self, indices, values):
        if self.pending is None or not torch.equal(indices, self.pending):
            raise ValueError("expected the chosen ordered indices")
        if values.dtype != torch.float32 or values.shape != (14, 112) or not torch.isfinite(values).all():
            raise ValueError("invalid reveal")
        self.y.zero_()
        self.y[0].index_copy_(1, self.pending.to(self.d), values.T)
        self.eps.normal_(generator=self.rng)
        late = None
        if not self.t:
            b, s, *_ = self.model.receive(self.y, self.mask, None, None, self.eps, 0)
            copy_state(self.b, b)
            copy_state(self.s, s)
        else:
            back = self.t >= 2 and self.delayed
            if self.use_graph:
                g, late = self.graphs[back]
                g.replay()
            else:
                late = self.update(back)
        self.t += 1
        self.pending = None
        return self.s.image[0].clone(), None if late is None else late[0].clone()


@torch.no_grad()
def check_live(api, eager, video):
    for arm in (False, True):
        api.adaptive = eager.adaptive = arm
        for delayed in (True, False):
            a, x, y, *_ = samples(api, video, "internal", delayed)
            b, u, v, *_ = samples(eager, video, "internal", delayed)
            np.testing.assert_array_equal(a, b)
            torch.testing.assert_close(x, u, atol=1.e-6, rtol=0)
            if delayed:
                torch.testing.assert_close(y, v, atol=1.e-6, rtol=0)
            for aa, bb in zip(api.b + api.s, eager.b + eager.s, strict=True):
                torch.testing.assert_close(aa, bb, atol=1.e-6, rtol=0)


def per_case(api, video, name, i):
    cases = {}
    truth = video.cpu().numpy()
    for arm in (("jump", "active") if i % 2 == 0 else ("active", "jump")):
        api.adaptive = arm == "active"
        rows, times, old = [], {}, None
        for mode in (("now", "late") if (i // 2) % 2 == 0 else ("late", "now")):
            m, y, u, dt, wall = samples(api, video, name, mode == "late")
            if not (m.sum(1) == 14).all() or not (m[:len(m)//8*8].reshape(-1, 8, 112).sum(1) == 1).all():
                raise ValueError("coverage")
            if old is not None:
                np.testing.assert_array_equal(m, old[0])
                if not torch.equal(old[1], y):
                    raise ValueError("delayed feedback")
            old = m, y
            display = (u if u is not None else y).cpu().numpy()
            if not np.array_equal(display[[0, -1]], y[[0, -1]].cpu().numpy()):
                raise ValueError("boundary")
            scores = evaluate(truth, display, m, display[0])
            if not np.isfinite(dt).all() or wall <= 0:
                raise ValueError("timing")
            rows.append(dict(case=i, arm=arm, mode=mode, wait_frames=int(u is not None),
                             wall_s=wall, cold_ms=dt[0, 1], first_warm_ms=dt[1, 1],
                             decision_ms=dt[2:, 0].mean(), steady_ms=dt[2:, 1].mean(), **scores))
            times[mode] = dict(dt=dt.tolist(), wall=wall)
        phases = m[:, :8].argmax(1)
        if not api.adaptive:
            np.testing.assert_array_equal(phases, (3 * np.arange(len(m))) % 8)
        cases[arm] = dict(rows=rows, times=times, phases=phases.tolist())
    return cases


@torch.no_grad()
def diagnostics(model, policy, group, start, d):
    """After the test, audit one-step counterfactuals on fixed independent histories.

    No label or reconstructed output enters the policy. Only candidate values
    for the actual remaining phases in the current block count.
    """
    x, lengths = batch_data(group, d)
    gen = torch.Generator(device=d).manual_seed(128039 + start)
    b = s = None
    sums = x.new_zeros(len(group), 14, dtype=torch.float64)
    for t in range(x.shape[1]):
        truth = x[:, t]
        q = jump(t, len(group), d)
        mask = mask_of(q)
        eps = rng_noise(x, gen)
        if t >= 2 and t % 8 == (2 + (t // 8) % 4):
            # The ranking is computed and committed before the eight reveals.
            proposed = policy.plan(b, t)
            best = lambda a: a.gather(1, proposed[:, None])[:, 0]
            fixed = lambda a: a.gather(1, q[:, None])[:, 0]
            now, lag = all_actions(model, b, s, truth, x[:, t-1], eps, t)
            gain = now + lag
            maximum = gain.masked_fill(b.seen, -torch.inf).max(1).values
            metrics = torch.stack([best(now)-fixed(now), best(lag)-fixed(lag),
                                   maximum-fixed(gain), (proposed != q).float(),
                                   (best(gain) > fixed(gain)).float(), torch.ones_like(maximum)], 1)
            sums[:, 8:] += metrics.double() * (lengths > t)[:, None]
        b, s, _, _, ctx = model.receive(reveal(truth, mask), mask, b, s, eps, t, False)
        if t:
            target = low(truth)
            missing = (~mask)[:, None]
            def risk(v):
                return ((v - target).square() * missing).mean((1, 2)) * 8 / 7
            a = b.current
            energy = (a.var(1, unbiased=True) * missing).mean((1, 2)) * 8 / 7
            r = risk(a.mean(1))
            spread = (a.std(1, unbiased=False) * missing).mean((1, 2)) * 8 / 7
            marginal = ((a - target[:, None]).abs().mean(1) * missing).mean((1, 2)) * 8/7
            weights = a.new_tensor([-3., -1., 1., 3.])[None, :, None, None]
            correction = ((a.sort(1).values * weights).sum(1) * missing).mean((1, 2)) * 8/7/12
            stats = torch.stack([risk(ctx[2]), risk(ctx[3]), risk(ctx[0][:, 0]), r, energy,
                                 spread, marginal-correction, torch.ones_like(r)], 1)
            sums[:, :8] += stats.double() * (lengths > t)[:, None]
    rows = []
    for i, a in enumerate(sums.cpu().numpy()):
        n, p = a[7], a[13]
        if n < 1 or p < 1 or not np.isfinite(a).all():
            raise ValueError("empty diagnostic")
        rows.append(dict(case=i+start, updates=int(n), probes=int(p),
                         prior_mse=a[0]/n, local_mse=a[1]/n, center_mse=a[2]/n,
                         draw_mean_mse=a[3]/n, particle_var=a[4]/n, spread=a[5]/n,
                         crps=a[6]/n, now_gain_vs_jump=a[8]/p, lag_gain_vs_jump=a[9]/p,
                         oracle_margin=a[10]/p, changed=a[11]/p, wins=a[12]/p))
    return rows


def paired(values, name, metric):
    a = np.asarray(values, dtype=np.float64)
    gen = np.random.default_rng(701)
    draws = gen.choice(a, size=(5000, len(a)), replace=True).mean(1)
    return dict(contrast=name, metric=metric, n=len(a), difference=a.mean(),
                low=np.quantile(draws, .025), high=np.quantile(draws, .975),
                positive=int((a > 0).sum()), median=np.median(a), worst=a.min())


def aggregate(out, jobs, diag):
    timing, rows, score, pair = [], [], [], []
    keys = ("all_psnr", "all_ssim", "all_unobserved_mae", "all_mae", "all_temporal_mae",
            "cold_psnr", "warm_psnr", "tail_psnr")
    data = {}
    for arm in ("jump", "active"):
        group = [c[arm] for c in jobs]
        timing.extend(dict(arm=arm, **t) for t in summarize(group, False))
        for mode in ("now", "late"):
            g = [v for c in group for v in c["rows"] if v["mode"] == mode]
            rows.extend(g)
            n = sum(r["frames"] for r in g)
            if len(g) != 500 or n != 88167 or [r["case"] for r in g] != list(range(500)):
                raise ValueError("test coverage")
            data[arm+"_"+mode] = {k:np.array([r[k] for r in g]) for k in keys}
            t = {r["metric"]:r["mean"] for r in timing if r["mode"] == mode and r["arm"] == arm}
            score.append(dict(arm=arm, mode=mode, videos=len(g), frames=n,
                              **{k:v.mean() for k,v in data[arm+"_"+mode].items()},
                              **t, fps=n/sum(r["wall_s"] for r in g)))
    for a,b in [("active_now","jump_now"), ("active_late","jump_late"),
                ("active_late","active_now"), ("jump_late","jump_now")]:
        for k in keys:
            pair.append(paired(data[a][k]-data[b][k], a+" minus "+b, k))
    for k in ("now_gain_vs_jump", "lag_gain_vs_jump", "oracle_margin", "changed", "wins"):
        pair.append(paired([row[k] for row in diag], "same fixed history", k))
    pair.append(paired([np.mean(np.array(c["active"]["phases"]) != c["jump"]["phases"]) for c in jobs],
                       "active vs jump", "fraction_different"))
    table(out / "performance.csv", score)
    table(out / "paired.csv", pair)
    table(out / "timing.csv", timing)
    table(out / "cases.csv", rows)
    table(out / "mechanism.csv", diag)
    print("RESULTS", score, flush=True)


@torch.no_grad()
def test_full(out, data, names, model, policy, d, sig):
    api = Live(model, policy, d, True)
    eager = Live(model, policy, d, False)
    # Validate capture before using it for any result. Never rerank checkpoints.
    fixture = torch.rand(19,112,112, device=d) * 2 - 1
    check_live(api, eager, fixture)
    print("GRAPH_EQUIVALENCE_OK", flush=True)
    jobs = []
    start = time.monotonic()
    for i, name in enumerate(names):
        path = out / "videos" / f"{i:03d}.json"
        if not path.exists():
            x = frame_data(data, "test", name, None).to(d)
            case = per_case(api, x, name, i)
            atomic_json(path, dict(sig=sig, case=case))
        payload = json.loads(path.read_text(encoding="utf8"))
        if payload["sig"] != sig:
            raise ValueError("different system")
        jobs.append(payload["case"])
        if i < 2 or (i+1) % 25 == 0:
            print("NATIVE_TEST", i+1, "of", len(names), "seconds", round(time.monotonic()-start, 1), flush=True)
    diag = []
    for i in range(0, len(names), BATCH):
        path = out / "audit" / f"{i:03d}.json"
        if not path.exists():
            videos = [frame_data(data, "test", v, None) for v in names[i:i+BATCH]]
            order = diagnostics(model, policy, videos, i, d)
            atomic_json(path, dict(sig=sig, rows=order))
        batch = json.loads(path.read_text(encoding="utf8"))
        if batch["sig"] != sig:
            raise ValueError("different diagnostic")
        diag += batch["rows"]
        if i % 80 == 0:
            print("NATIVE_AUDIT", i + len(batch["rows"]), flush=True)
    aggregate(out, jobs, diag)
