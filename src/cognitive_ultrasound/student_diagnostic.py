"""Locate the first bad operator or gradient in the original first training clip."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .fast_belief.runner import configure, environment
from .preparation.common import atomic_json, emit
from .sequence_belief_train import seed_for
from .student_flow import (
    CHART,
    PARTICLES,
    StudentFlow,
    fp32_attention,
    latent_alignment_loss,
    to_tokens,
)
from .student_protocol import (
    CANDIDATES,
    GRADIENT_FRAMES,
    RNG_SEED,
    archive_arrays,
    artifact,
    committed,
    verified_teacher,
)
from .student_train import case_inputs, initial


class BadValue(FloatingPointError):
    pass


def require_finite(value, where):
    if not torch.isfinite(value).all():
        raise BadValue(where)


def numerical_trace(
    candidate, arrays, name, device, *, stable, math, limit, trace_at=None
):
    torch.manual_seed(RNG_SEED)
    rng = torch.Generator(device=device).manual_seed(seed_for(RNG_SEED, name, "train"))
    model = StudentFlow(candidate, stable=stable).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    with torch.no_grad():
        state = initial(model, arrays, device, rng)
    index = 0
    stage = "initial"
    trace = {}
    maxima = []
    hooks = []

    def watch(label):
        def record(_module, _inputs, outputs):
            if index not in (trace_at or ()):
                return
            for token in outputs if isinstance(outputs, tuple) else (outputs,):
                if not isinstance(token, torch.Tensor):
                    continue
                require_finite(token, f"{stage} / {label} / forward")
                if token.requires_grad:
                    at = index
                    op = stage

                    def grad_hook(grad):
                        if not torch.isfinite(grad).all() and not trace:
                            trace.update(frame=at, operator=label, phase=op)

                    token.register_hook(grad_hook)

        return record

    if trace_at is not None:
        hooks = [
            obj.register_forward_hook(watch(key))
            for key, obj in model.named_modules()
            if key
        ]
    try:
        require_finite(state, stage)
        with fp32_attention(math):
            for start in range(1, limit, GRADIENT_FRAMES):
                end = min(start + GRADIENT_FRAMES, limit)
                optimizer.zero_grad(set_to_none=True)
                for index in range(start, end):
                    measured, mask = case_inputs(arrays, index, device)
                    pair = torch.as_tensor(
                        arrays["posterior"][index : index + 1], device=device
                    )
                    score = torch.as_tensor(
                        arrays["raw_scores"][index : index + 1], device=device
                    )
                    eps = to_tokens(
                        torch.randn(1, PARTICLES, *CHART, device=device, generator=rng),
                        model.layout,
                    )
                    clock = torch.rand(1, device=device, generator=rng)
                    stage = "CFM loss"
                    loss, _ = latent_alignment_loss(
                        model, state, measured, mask, pair, score, clock, eps
                    )
                    require_finite(loss, stage)
                    stage = "gradients"
                    (loss / (end - start)).backward()
                    bad = [
                        key
                        for key, param in model.named_parameters()
                        if param.grad is not None
                        and not torch.isfinite(param.grad).all()
                    ]
                    if bad:
                        raise BadValue(f"nonfinite parameter gradients: {bad}")
                    stage = "Euler update"
                    with torch.no_grad():
                        state = model.advance(state, measured, mask, eps, 2)
                    require_finite(state, stage)
                    maxima.append(float(state.abs().max()))
                stage = "gradient norm and clipping"
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
    except (FloatingPointError, RuntimeError) as error:
        return dict(
            failed=True,
            frame=index,
            phase=stage,
            error=str(error),
            trace=trace,
            state_maxima=maxima,
        )
    finally:
        for hook in hooks:
            hook.remove()
    return dict(failed=False, frames=limit, state_maxima=maxima)


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher", type=Path)
    source.add_argument("--npz", type=Path)
    parser.add_argument("--case")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--frames", type=int, default=0, help="0 uses the complete case"
    )
    parser.add_argument("--cpu", action="store_true")
    a = parser.parse_args()
    if a.teacher:
        manifest = verified_teacher(a.teacher)
        name = (
            a.case
            or np.random.default_rng(RNG_SEED)
            .permutation(manifest["groups"]["train"])[0]
            .item()
        )
        path = artifact(a.teacher, "teacher", "train", name)
        if not committed(path):
            raise ValueError("Uncommitted legacy teacher case")
    else:
        path = a.npz
        if not a.case:
            parser.error(
                "--case is required with --npz to reproduce the original per-case seed"
            )
        name = a.case
    arrays = archive_arrays(path)
    limit = min(a.frames or len(arrays["posterior"]), len(arrays["posterior"]))
    if limit < 2:
        parser.error("At least two frames are required")
    device = configure(a.cpu, 3)
    rows = []
    for candidate in CANDIDATES[2:]:
        for mode, stable, math in [
            ("legacy-default", False, False),
            ("legacy-math", False, True),
            ("bounded-math", True, True),
        ]:
            trial = numerical_trace(
                candidate, arrays, name, device, stable=stable, math=math, limit=limit
            )
            if trial["failed"]:
                frame = trial["frame"]
                retry = numerical_trace(
                    candidate,
                    arrays,
                    name,
                    device,
                    stable=stable,
                    math=math,
                    limit=limit,
                    trace_at=range(max(1, frame - 7), frame + 1),
                )
                trial["traced_retry"] = {
                    key: value for key, value in retry.items() if key != "state_maxima"
                }
            row = dict(candidate=candidate, mode=mode, **trial)
            rows.append(row)
            emit(
                "STUDENT_DIAGNOSTIC",
                **{key: value for key, value in row.items() if key != "state_maxima"},
            )
            atomic_json(
                a.output,
                dict(
                    case=name, environment=environment(device), frames=limit, modes=rows
                ),
            )
    if any(row["failed"] for row in rows if row["mode"] == "bounded-math"):
        raise RuntimeError(
            "The bounded model passed neither diagnosis nor validation for all attention candidates"
        )


if __name__ == "__main__":
    main()
