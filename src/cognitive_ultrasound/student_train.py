"""Equal-exposure student training, exact case resume and autonomous acquisitions."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .fast_belief.runner import checkpoint, configure, environment, load, restore, save
from .hybrid_contract import sample
from .preparation.common import atomic_json, digest, emit, read_json
from .provenance import sha256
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
    CLIP_PROTOCOL,
    LARGE_PROTOCOLS,
    MID_PROTOCOL,
    GRADIENT_FRAMES,
    MILESTONES,
    RNG_SEED,
    artifact,
    choose_checkpoint,
    compact_validation_trace,
    commit_array,
    committed,
    frames_for,
    grouped_quality,
    read_case,
    verified_teacher,
)


def generator(device, *values):
    return torch.Generator(device=device).manual_seed(seed_for(RNG_SEED, *values))


def normal(shape, device, rng):
    return torch.randn(shape, device=device, generator=rng)


def case_inputs(arrays, index, device):
    mask = torch.as_tensor(arrays["mask"][index : index + 1], device=device)
    columns = torch.as_tensor(np.flatnonzero(arrays["mask"][index]), device=device)
    values = torch.as_tensor(arrays["measurements"][index].T.copy(), device=device)
    frame = torch.zeros((1, 112, 112), device=device).index_copy(
        2, columns, values.unsqueeze(0)
    )
    return frame, mask


def initial(model, teacher, device, rng):
    first, mask = case_inputs(teacher, 0, device)
    pair = torch.as_tensor(teacher["posterior"][:1], device=device)
    eps = None if getattr(model, "deterministic", False) else normal(
        (1, 2, *CHART), device, rng
    )
    return model.initialize(pair, mask, first, eps)


def train_video(model, optimizer, arrays, name, device, *, training_seed=RNG_SEED):
    rng = torch.Generator(device=device).manual_seed(
        seed_for(training_seed, name, "train")
    )
    with torch.no_grad():
        state = initial(model, arrays, device, rng)
    frames = len(arrays["posterior"])
    running = torch.zeros((), device=device)
    steps = 0
    totals = torch.zeros(4, device=device)
    for start in range(1, frames, GRADIENT_FRAMES):
        end = min(start + GRADIENT_FRAMES, frames)
        optimizer.zero_grad(set_to_none=True)
        for index in range(start, end):
            measured, mask = case_inputs(arrays, index, device)
            pair = torch.as_tensor(
                arrays["posterior"][index : index + 1], device=device
            )
            raw_scores = torch.as_tensor(
                arrays["raw_scores"][index : index + 1], device=device
            )
            eps = to_tokens(normal((1, PARTICLES, *CHART), device, rng), model.layout)
            clock = torch.rand((1,), device=device, generator=rng)
            loss, metrics = latent_alignment_loss(
                model, state, measured, mask, pair, raw_scores, clock, eps
            )
            (loss / (end - start)).backward()
            with torch.no_grad():
                # The teacher posterior is used only in the loss. Follow the student's own state.
                state = model.advance(state, measured, mask, eps, 2)
                running += loss.detach()
                totals += torch.stack([v.detach() for v in metrics])
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        steps += 1
    mean_loss = float(running) / (frames - 1)
    if not torch.isfinite(state).all() or not np.isfinite(mean_loss):
        raise FloatingPointError(f"Student trajectory diverged for {name}")
    return dict(
        updates=steps,
        warm_frames=frames - 1,
        loss=mean_loss,
        losses=(totals / (frames - 1)).cpu().tolist(),
    )


def training_run(model, candidate, teacher, data, output, contract, device):
    env = environment(device)
    stamp = dict(
        candidate=candidate,
        teacher=digest(contract),
        gpu=env["gpu"],
        torch=str(env["torch"]),
        cuda=env["cuda"],
        precision="FP32 / TF32 disabled",
    )
    gpu_dir = output / "runtime"
    gpu_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(gpu_dir / "training_environment.json", env)
    last = output / "last.pt"
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    names = (
        np.random.default_rng(RNG_SEED)
        .permutation(contract["groups"]["train"])
        .tolist()
    )
    train_count = contract["training_frames"] - len(names)
    state = dict(
        identity=stamp,
        cases=0,
        frames=0,
        updates=0,
        seconds=0.0,
        milestones=[],
        peak_cuda_bytes=0,
    )
    if last.is_file():
        saved = load(last, device)
        if saved["state"]["identity"] != stamp:
            raise ValueError("Training identity changed at resume")
        state = restore(saved, model, optimizer)
        for m in state["milestones"]:
            if sha256(output / f"checkpoint-{m['milestone']}.pt") != m["sha256"]:
                raise ValueError("Milestone checkpoint hash differs")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for i, name in enumerate(names[state["cases"] :], state["cases"]):
        tick = time.perf_counter()
        model.train()
        arrays = read_case(teacher, contract, data, "train", name)
        summary = train_video(model, optimizer, arrays, name, device)
        state["frames"] += summary["warm_frames"]
        state["updates"] += summary["updates"]
        state["cases"] = i + 1
        state["seconds"] += time.perf_counter() - tick
        if device.type == "cuda":
            state["peak_cuda_bytes"] = max(
                state["peak_cuda_bytes"], torch.cuda.max_memory_allocated(device)
            )
        for milestone in MILESTONES:
            if state["frames"] * 100 >= train_count * milestone and all(
                m["milestone"] != milestone for m in state["milestones"]
            ):
                weight = output / f"checkpoint-{milestone}.pt"
                save(
                    weight,
                    dict(model=model.state_dict(), milestone=milestone, identity=stamp),
                )
                state["milestones"].append(
                    dict(
                        milestone=milestone,
                        frames=state["frames"],
                        cases=i + 1,
                        updates=state["updates"],
                        seconds=state["seconds"],
                        sha256=sha256(weight),
                    )
                )
        atomic_json(
            artifact(output, "training", "train", name, ".json"),
            dict(case=name, **summary),
        )
        save(last, checkpoint(model, optimizer, state))
        if i == 0 or (i + 1) % 8 == 0 or i + 1 == len(names):
            emit(
                "STUDENT_TRAIN",
                candidate=candidate,
                cases=i + 1,
                total=len(names),
                **summary,
            )
    if state["frames"] != train_count or [
        m["milestone"] for m in state["milestones"]
    ] != list(MILESTONES):
        raise ValueError("Student missed part of the locked training exposure")
    atomic_json(output / "training.json", state)
    return state


@torch.inference_mode()
def acquire(model, frames, teacher, name, steps, device):
    with fp32_attention(model.stable and model.family != "grid"):
        return measure_trajectory(model, frames, teacher, name, steps, device)


def measure_trajectory(model, frames, teacher, name, steps, device):
    rng = generator(device, name, "online")
    started = time.perf_counter()
    state = initial(model, teacher, device, rng)
    action = model.action(state)[0].cpu().numpy()
    bridge = time.perf_counter() - started
    masks = [teacher["mask"][0]]
    measured = [sample(frames[0], masks[0])]
    timing = []
    for i, frame in enumerate(frames[1:], 1):
        masks.append(action)
        measured.append(sample(frame, action))
        if i + 1 == len(frames):
            break
        begin = time.perf_counter()
        y = torch.as_tensor(measured[-1][..., 0][None].copy(), device=device)
        m = torch.as_tensor(action[None], device=device)
        eps = (
            None if getattr(model, "deterministic", False)
            else to_tokens(normal((1, PARTICLES, *CHART), device, rng), model.layout)
        )
        state = model.advance(state, y, m, eps, steps)
        action = model.action(state)[0].cpu().numpy()
        timing.append(time.perf_counter() - begin)
    if not torch.isfinite(state).all():
        raise FloatingPointError("Student inference produced non-finite state")
    return dict(
        mask=np.stack(masks),
        measurement=np.stack(measured),
        action_s=np.asarray(timing),
        bridge_s=bridge,
        stream_s=time.perf_counter() - started,
        seed=teacher["seed"],
        peak_cuda_bytes=(
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        ),
    )


def checkpoint_choice(output, contract):
    rows = []
    for source in read_json(output / "training.json")["milestones"]:
        ref = [
            read_json(
                artifact(output, "replay", f"{source['milestone']}-2nfe", n, ".json")
            )
            for n in contract["learning_cases"]
        ]
        rows.append(dict(**source, quality=grouped_quality(ref)))
    chosen = choose_checkpoint(rows)
    selection = output / "selected.json"
    record = dict(milestone=chosen, curve=rows)
    if selection.is_file() and read_json(selection) != record:
        raise ValueError("Previously locked student checkpoint changed")
    weight = output / f"checkpoint-{chosen}.pt"
    selected = output / "selected.pt"
    if selected.is_file() and sha256(selected) != sha256(weight):
        raise ValueError("Previously selected model checkpoint changed")
    if not selected.is_file():
        import shutil

        tmp = selected.with_suffix(".tmp")
        shutil.copyfile(weight, tmp)
        tmp.replace(selected)
    atomic_json(selection, record)
    return selected


def run_acquisition(
    model,
    teacher,
    output,
    contract,
    data,
    device,
    label,
    group,
    names,
    weight,
    choices,
    validation=None,
):
    model.load_state_dict(load(weight, device)["model"], strict=True)
    model.eval()
    model_sha = sha256(weight)
    gpu = environment(device)["gpu"]
    for steps in choices:
        section = f"{label}-{steps}nfe"
        for i, name in enumerate(names):
            file = artifact(output, "acquired", section, name)
            if committed(file):
                receipt = read_json(file.with_suffix(".json"))
                if receipt["checkpoint"] != model_sha or receipt["gpu"] != gpu:
                    raise ValueError(
                        "Committed acquisition belongs to a different student"
                    )
                if (
                    validation is not None
                    and receipt.get("source") != validation["files"][name]["file"]
                ):
                    raise ValueError(
                        "Committed full-validation trace belongs to another source"
                    )
                continue
            started = time.perf_counter()
            if validation is None:
                arrays = read_case(teacher, contract, data, group, name)
            else:
                from .student_full_val import read_case as read_validation

                arrays = read_validation(teacher, validation, data, name)
            frames = frames_for(data, group, name)
            if (
                validation is not None
                and len(frames) != validation["files"][name]["count"]
            ):
                raise ValueError("Validation must cover the complete source video")
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            result = acquire(model, frames, arrays, name, steps, device)
            if i == 0:
                # Same seed/state and measured data, with every never-acquired pixel changed.
                changed = np.where(result["mask"][:, None, :, None], frames, -frames)
                audit = acquire(model, changed, arrays, name, steps, device)
                if not np.array_equal(audit["mask"], result["mask"]):
                    raise AssertionError("Student acquisition used an unacquired pixel")
            compact = (
                compact_validation_trace(result, validation["files"][name]["file"])
                if validation is not None
                else {}
            )
            commit_array(
                file,
                result,
                case=name,
                checkpoint=model_sha,
                steps=steps,
                gpu=gpu,
                case_compute_s=time.perf_counter() - started,
                **compact,
            )
            if i in (0, len(names) - 1) or (i + 1) % 8 == 0:
                emit("STUDENT_ACQUIRE", section=section, cases=i + 1, total=len(names))


def lock_model_run(output, contract, candidate, device):
    record = dict(
        candidate=candidate,
        teacher=digest(contract),
        gpu=environment(device)["gpu"],
        revision=(output / "revision.txt").read_text().strip(),
    )
    marker = output / "model_run.json"
    if marker.is_file() and read_json(marker) != record:
        raise ValueError("Mixed student identity or GPU model")
    atomic_json(marker, record)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage", choices=("curve", "develop", "confirm", "test", "validate-full")
    )
    p.add_argument("--candidate", choices=CANDIDATES, required=True)
    for key in ("teacher", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--weight", type=Path)
    p.add_argument("--round", type=int)
    a = p.parse_args()
    contract = verified_teacher(a.teacher)
    device = configure(False, 3)
    torch.manual_seed(RNG_SEED)
    if a.stage == "confirm":
        locked = read_json(a.teacher / "shortlist.json")
        if locked["teacher"] != digest(contract) or a.candidate not in [
            v["candidate"] for v in locked["shortlisted"]
        ]:
            raise ValueError("Confirmation requires a locked development shortlist")
        source = locked["models"][a.candidate]
        if (
            a.weight.resolve() != (Path(source["folder"]) / "selected.pt").resolve()
            or sha256(a.weight) != source["model_sha"]
        ):
            raise ValueError(
                "Confirmation checkpoint differs from the locked selection"
            )
        a.output.mkdir(parents=True, exist_ok=True)
        atomic_json(
            a.output / "confirmation_source.json", dict(candidate=a.candidate, **source)
        )
    else:
        lock_model_run(a.output, contract, a.candidate, device)
    clip_protocol = contract["protocol"] in (CLIP_PROTOCOL, *LARGE_PROTOCOLS)
    model = StudentFlow(a.candidate, stable=clip_protocol).to(device)
    if a.stage == "validate-full":
        from .student_full_val import is_formal_round, validation_contract

        val = validation_contract(a.teacher, contract)
        if not is_formal_round(val, a.round):
            raise ValueError("Unexpected formal full-validation round")
        weight = a.output / f"checkpoint-round-{a.round}.pt"
        state = read_json(a.output / "round_training" / f"{a.round}.json")
        if state["checkpoint_sha256"] != sha256(weight):
            raise ValueError("Formal validation weight changed")
        started = time.perf_counter()
        run_acquisition(
            model,
            a.teacher,
            a.output,
            contract,
            a.data,
            device,
            f"round-{a.round}",
            "validation",
            val["cases"],
            weight,
            (2,),
            validation=val,
        )
        receipt = a.output / "round_acquisition" / f"{a.round}.json"
        if not receipt.is_file():
            atomic_json(receipt, dict(seconds=time.perf_counter() - started))
    elif a.stage == "curve":
        state = training_run(
            model, a.candidate, a.teacher, a.data, a.output, contract, device
        )
        for point in state["milestones"]:
            label = str(point["milestone"])
            run_acquisition(
                model,
                a.teacher,
                a.output,
                contract,
                a.data,
                device,
                label,
                "develop",
                contract["learning_cases"],
                a.output / f"checkpoint-{label}.pt",
                (2,),
            )
    elif a.stage in ("develop", "test"):
        if a.stage == "test" and contract["protocol"] not in LARGE_PROTOCOLS:
            raise ValueError("Full test requires the full protocol")
        chosen = (
            a.output / "selected.pt"
            if clip_protocol
            else checkpoint_choice(a.output, contract)
        )
        if clip_protocol:
            selection = read_json(a.output / "selected.json")
            if sha256(chosen) != selection["checkpoint_sha256"]:
                raise ValueError("Clip selection changed")
            if a.stage == "test":
                from .student_full_val import verify_selection, validation_contract

                verify_selection(a.output, validation_contract(a.teacher, contract))
        run_acquisition(
            model,
            a.teacher,
            a.output,
            contract,
            a.data,
            device,
            "selected" if a.stage == "develop" else "test",
            a.stage,
            contract["groups"][a.stage],
            chosen,
            (
                (2,)
                if a.stage == "test" and contract["protocol"] == MID_PROTOCOL
                else (1, 2)
            ),
        )
    else:
        run_acquisition(
            model,
            a.teacher,
            a.output,
            contract,
            a.data,
            device,
            "confirm",
            "confirm",
            contract["groups"]["confirm"],
            a.weight,
            (1, 2),
        )


if __name__ == "__main__":
    main()
