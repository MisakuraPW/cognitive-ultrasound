"""Untimed probes, CUDA event attribution, and synchronized streaming latency."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .fast_belief.runner import configure, environment
from .flow_attribution import SEED, case_path, timing_root
from .flow_attribution_torch import (
    begin,
    coarse_forecast,
    dispersion,
    load_models,
    npz,
    observation,
)
from .hybrid_bridge import cold_features, rng_for
from .hybrid_contract import case_file, rotation, sample, truth
from .preparation.common import atomic_json, emit
from .sequence_belief import choose


def synchronized(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def action(model, state, measured, mask, noise, steps):
    source, cond = model.conditioned(measured, mask, state, noise, False, True)
    state = model.integrate(source, cond, steps)
    return state, model.next_lines(state)[0]


@torch.no_grad()
def stream(model, bridge, frames, cold, name, device):
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    tick = time.perf_counter()
    state, rng = begin(model, bridge, cold, name, device)
    model.next_lines(state)[0].cpu()
    handoff_wall = time.perf_counter() - tick
    values, host = [], []
    probe = None
    for t, frame in enumerate(frames[1:], 1):
        tick = time.perf_counter()
        columns = rotation(cold["mask"], t)
        y = sample(frame, columns)
        host.append(time.perf_counter() - tick)
        tick = time.perf_counter()
        measured, mask = observation(y, columns, device)
        noise = torch.randn(state.shape, device=device, generator=rng)
        if t == 6:
            probe = (state, y, columns, noise)
        state, scan = action(model, state, measured, mask, noise, 2)
        scan.cpu()
        values.append(time.perf_counter() - tick)
    if not torch.isfinite(state).all() or probe is None:
        raise ValueError("Invalid timing input, or no stable frame")
    return (
        dict(
            action_s={"flow_4p_2nfe": values[4:-1]},
            first_warm_s=values[0],
            host_measurement_s=host,
            stream_wall_s=time.perf_counter() - started,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(device),
            cold_s=float(cold["seconds"]),
            cold_source="1918945",
            handoff_wall_s=handoff_wall,
        ),
        probe,
    )


@torch.no_grad()
def workload_curve(model, probe, device):
    history, y, columns, noise = probe
    values = {}
    mem = {}
    for particles in (4, 2):
        # For K=2, keep one descendant from each of the two cold parents.
        ids = [0, 1, 2, 3] if particles == 4 else [0, 2]
        source, eps = history[:, ids], noise[:, ids]
        for steps in (1, 2):
            key = f"flow_{particles}p_{steps}nfe"
            times = []
            torch.cuda.reset_peak_memory_stats(device)
            for n in range(23):
                tick = time.perf_counter()
                obs, mask = observation(y, columns, device)
                _, scan = action(model, source, obs, mask, eps, steps)
                scan.cpu()
                if n >= 3:
                    times.append(time.perf_counter() - tick)
            values[key] = times
            mem[key] = torch.cuda.max_memory_allocated(device)
    return values, mem


class EventTape:
    def __init__(self, device):
        self.device = device
        self.ranges = []
        self.active = {}

    def begin(self, name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.active[name] = (event, time.perf_counter())

    def end(self, name):
        a, start = self.active.pop(name)
        b = torch.cuda.Event(enable_timing=True)
        b.record()
        self.ranges.append((name, a, b, (time.perf_counter() - start) * 1000))

    @contextmanager
    def mark(self, name):
        with torch.profiler.record_function(name):
            self.begin(name)
            try:
                yield
            finally:
                self.end(name)

    def hook(self, module, name):
        return (
            module.register_forward_pre_hook(lambda *_: self.begin(name)),
            module.register_forward_hook(lambda *_: self.end(name)),
        )

    def results(self):
        synchronized(self.device)
        samples = defaultdict(list)
        for name, a, b, wall in self.ranges:
            samples[name].append(dict(gpu_event_ms=a.elapsed_time(b), cpu_wall_ms=wall))
        result = {
            name: {k: float(np.mean([r[k] for r in values])) for k in values[0]}
            for name, values in samples.items()
        }
        if "condition_total" in result:
            # Exclusive GPU estimate only for nested, non-overlapping ranges on the same stream.
            keys = ("observation_encoder", "residual_head_conv", "residual_write_conv")
            result["condition_remaining_gpu_estimate"] = {
                "gpu_event_ms": max(
                    0,
                    result["condition_total"]["gpu_event_ms"]
                    - sum(result[k]["gpu_event_ms"] for k in keys),
                )
            }
        return result


@torch.no_grad()
def instrument_frame(model, probe, device, tape):
    state, y, columns, noise = probe
    with tape.mark("measurement_h2d_and_mask"):
        measured, mask = observation(y, columns, device)
    handles = (
        *tape.hook(model.obs, "observation_encoder"),
        *tape.hook(model.line_head, "residual_head_conv"),
        *tape.hook(model.residual_adapter, "residual_write_conv"),
    )
    try:
        with tape.mark("particle_noise"):
            # Time generating the same-shaped noise separately, without changing the fixed probe.
            _ = torch.randn(
                state.shape, device=device, generator=rng_for(device, "timed_noise")
            )
        with tape.mark("condition_total"):
            current, condition = model.conditioned(
                measured, mask, state, noise, False, True
            )
    finally:
        for handle in handles:
            handle.remove()
    for k in range(2):
        with tape.mark(f"velocity_{k+1}"):
            step = model.field(
                current, current.new_full((current.shape[0],), k / 2), condition
            )
        with tape.mark(f"integrate_{k+1}"):
            current = current + step / 2
    with tape.mark("future_line_readout"):
        lat = current[:, :, 2]
        coarse = coarse_forecast(model.line_head, lat.flatten(0, 1), model.depth_lift)
    with tape.mark("angle_interpolation"):
        values = F.linear(coarse, model.angle_lift).reshape(*lat.shape[:2], 16, 112)
    with tape.mark("particle_variance"):
        scores = dispersion(values)
    with tape.mark("greedy_14_and_neighbor_discount"):
        scan = choose(scores)
    host = torch.empty(scan.shape, dtype=scan.dtype, device="cpu", pin_memory=True)
    with tape.mark("action_d2h_device"):
        host.copy_(scan, non_blocking=True)
    now = time.perf_counter()
    synchronized(device)
    return host, (time.perf_counter() - now) * 1000


@torch.no_grad()
def profile(model, bridge, cold, probe, device, output):
    tape = EventTape(device)
    with tape.mark("cold_VAE"):
        z, obs = cold_features(model, cold, device)
    with tape.mark("cold_handoff_and_select"):
        rng = rng_for(device, "cold_timing")
        state = bridge(z, obs, torch.randn(z.shape, device=device, generator=rng))
        model.next_lines(state)[0]
    for i in range(3):
        host, wait = instrument_frame(model, probe, device, tape)
    staged = tape.results()
    history, y, columns, noise = probe
    obs, mask = observation(y, columns, device)
    _, expected = action(model, history, obs, mask, noise, 2)
    if not torch.equal(host, expected.cpu()):
        raise AssertionError("Instrumentation changed the fixed action")
    try:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
        ) as profile:
            instrument_frame(model, probe, device, EventTape(device))
        profile.export_chrome_trace(str(output / "profiler.json"))
        rows = sorted(
            profile.key_averages(), key=lambda x: x.self_device_time_total, reverse=True
        )
        operators = [
            dict(
                op=r.key,
                gpu_self_us=r.self_device_time_total,
                cpu_self_us=r.self_cpu_time_total,
                calls=r.count,
            )
            for r in rows[:30]
        ]
    except (RuntimeError, AttributeError) as error:
        # Event traces and formal timing remain usable if CUPTI is unavailable.
        operators = []
        emit("ATTRIBUTION_PROFILER_UNAVAILABLE", error=str(error))
        return dict(
            stages=staged,
            operators=operators,
            profiler_error=str(error),
            sync_after_queued_copy_ms=wait,
        )
    return dict(
        stages=staged,
        operators=operators,
        profiler_error=None,
        sync_after_queued_copy_ms=wait,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "jobs", "assets", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    device = configure(False, 3)
    torch.manual_seed(SEED)
    lock, prior, model, bridge, setup = load_models(a.jobs, a.assets, a.output, device)
    timefiles = timing_root(a.output)
    atomic_json(timefiles / "flow_timing_environment.json", environment(device))
    for i, name in enumerate(lock["protocol"]["groups"]["develop"][:4]):
        dst = case_path(timefiles, "flow_time", "develop", name, ".json")
        profile_file = timefiles / "profile.json"
        if dst.is_file() and (i or profile_file.is_file()):
            continue
        frames = truth(a.data, "development", name)
        cold = npz(case_file(prior / "cold", "development", name))
        record, probe = stream(model, bridge, frames, cold, name, device)
        values, peaks = workload_curve(model, probe, device)
        record.update(
            probe_s=values,
            probe_peak_bytes=peaks,
            setup_s=setup,
            gpu=torch.cuda.get_device_name(device),
            case=name,
        )
        if not i and not profile_file.is_file():
            atomic_json(
                profile_file, profile(model, bridge, cold, probe, device, timefiles)
            )
        atomic_json(dst, record)
        emit("ATTRIBUTION_FLOW_SPEED", case=name, cases=i + 1, total=4)
