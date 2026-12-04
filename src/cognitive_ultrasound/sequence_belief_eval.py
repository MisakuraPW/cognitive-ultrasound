"""Case-paired causal evaluation for the sequence belief flow."""
import time

import numpy as np
import torch

from .preparation.common import atomic_npz
from .sequence_belief import PARTICLES, crps, fixed_lines, line_features, observed
from .speedbench import measurements, statistics

METRICS = ("psnr", "ssim", "unobserved_mae")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def read_images(model, state, slot, y, mask):
    images = model.decode(state, slot, all_particles=True)
    return images[:, 0], torch.where(mask, y, images[:, 0]), torch.where(mask, y, images.mean(1))


def scores(truth, reconstruction, mask):
    arrays = [x[0].permute(1, 2, 0).cpu().numpy() for x in (truth, reconstruction, mask)]
    return measurements(*arrays)


def sample_image(path, views):
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [("Reference", views["target"]), ("Measured", views["observation"]),
              ("Immediate", views["now"]), ("One-frame late", views["late"])]
    frames += [(f"Particle {i+1}", p) for i, p in enumerate(views["particles"])]
    frames.append(("Next action (14 lines)", views["next_target"]))
    canvas = Image.new("RGB", (3 * 124, 3 * 136), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (label, value) in enumerate(frames):
        x, y = i % 3 * 124 + 6, i // 3 * 136 + 18
        gray = np.round(np.clip((value[0] + 1) * 127.5, 0, 255)).astype(np.uint8)
        canvas.paste(Image.fromarray(gray), (x, y))
        draw.text((x, y - 14), label, fill="black")
        if i == len(frames) - 1:
            for angle in views["next_lines"]:
                draw.line((x + int(angle), y, x + int(angle), y+111), fill="#eb9b36")
    temp = path.with_suffix(".tmp")
    canvas.save(temp, format="PNG")
    temp.replace(path)


@torch.no_grad()
def evaluate_case(model, sequence, seed, policy, steps=4, ablate=False, sample=None, full=True,
                  noise_source=False, reset_at=None, paired_steps=None):
    device = sequence.device
    rng = torch.Generator(device=device).manual_seed(seed)
    history = None
    action = fixed_lines(1, device)
    rows, views, groups = [], {}, []
    prior_truth = prior_y = prior_mask = None
    started = time.perf_counter()
    target_index = min(len(sequence) // 2, len(sequence) - 2)
    for i, frame in enumerate(sequence):
        t0 = time.perf_counter()
        measured, mask = observed(frame[None], action)
        noise = torch.randn((1, PARTICLES, 3, model.channels, 28, 28), generator=rng, device=device)
        reset = i == 0 or i == reset_at
        source, condition = model.conditioned(
            measured, mask, None if reset else history, noise, reset or noise_source, i > 0,
        )
        state = model.integrate(source, condition, steps)
        active = forecasts = dispersion = None
        if full or policy == "active":
            active, forecasts, dispersion = model.next_lines(state)
        if policy == "active":
            next_action = active
        elif policy == "rotate":
            next_action = fixed_lines(1, device, torch.tensor([(i + 1) % 112], device=device))
        else:
            next_action = action
        line_ids = np.flatnonzero(next_action[0].cpu().numpy()).tolist()
        sync(device)
        action_seconds = time.perf_counter() - t0
        if len(line_ids) != 14:
            raise ValueError("The action must contain fourteen distinct scan lines")

        raw = model.decode(state, 1)[:, 0]
        now = torch.where(mask, measured, raw)
        sync(device)
        display_seconds = time.perf_counter() - t0

        if full:
            if not (torch.isfinite(state).all() and torch.isfinite(forecasts).all()):
                raise FloatingPointError("Nonfinite latent particles or line forecasts")
            late = None
            if i:
                late_raw = model.decode(state, 0)[:, 0]
                late_projection = torch.where(prior_mask, prior_y, late_raw)
                sync(device)
                rows[-1]["late_read_increment_s"] = time.perf_counter() - t0 - display_seconds
                late_mean = read_images(model, state, 0, prior_y, prior_mask)[2]
                late = late_raw, late_projection, late_mean
            mean = read_images(model, state, 1, measured, mask)[2]
            row = dict(frame=i, lines=np.flatnonzero(action[0].cpu().numpy()).tolist(),
                       next_lines=line_ids, action_s=action_seconds, display_s=display_seconds,
                       now=scores(frame[None], now, mask), mean=scores(frame[None], mean, mask),
                       pre_projection_observed_mae=float((raw - measured).abs()[mask].mean()))
            if paired_steps is not None and i in (target_index, len(sequence)-1):
                branch = model.integrate(source, condition, paired_steps)
                branch_image = model.decode(branch, 1)[:, 0]
                row["same_state_steps"] = {
                    "steps": paired_steps,
                    "quality": scores(frame[None], torch.where(mask, measured, branch_image), mask),
                }
            if late is not None:
                rows[-1]["late"] = scores(prior_truth, late[1], prior_mask)
                rows[-1]["late_mean"] = scores(prior_truth, late[2], prior_mask)
                rows[-1]["late_pre_projection_observed_mae"] = float((late[0] - prior_y).abs()[prior_mask].mean())
            if ablate and i == target_index + 1:
                zero = torch.zeros_like(measured)
                # The branch shares the pre-update history, source noise and target projection.
                u, conditional = model.conditioned(zero, mask & False, history, noise, False, True)
                if not torch.equal(u, source):
                    raise AssertionError("Measurement ablation changed the source")
                shadow = model.integrate(u, conditional, steps)
                without = read_images(model, shadow, 0, prior_y, prior_mask)[1]
                rows[-1]["late_without_new_evidence"] = scores(prior_truth, without, prior_mask)
            if i + 1 < len(sequence):
                # Scoring starts after committing the action. It never feeds back into the state.
                true = (line_features(sequence[i + 1:i + 2]) - model.feature_mean) / model.feature_std
                error = (forecasts.mean(1) - true).abs().mean(1)[0]
                spread = dispersion[0]
                novel = ~action[0]
                row["line_crps"] = float(crps(forecasts, true).mean())
                row["line_crps_previously_unseen_angles"] = float(crps(forecasts, true)[0, :, novel].mean())
                groups.append(torch.stack((spread, error), dim=0).cpu().numpy())
            if sample is not None and i == target_index:
                views.update(target=frame.cpu().numpy(), observation=measured[0].cpu().numpy(),
                             particles=model.decode(state, 1, True)[0].cpu().numpy(),
                             scores=dispersion[0].cpu().numpy(), next_lines=np.array(line_ids),
                             now=now[0].cpu().numpy(), next_target=sequence[i+1].cpu().numpy())
            if sample is not None and i == target_index + 1:
                views["late"] = late[1][0].cpu().numpy()
        else:
            row = {"now": {"unobserved_mae": float((now - frame[None]).abs()[~mask].mean())}}
        rows.append(row)
        history, action = (None if noise_source else state), next_action
        prior_truth, prior_y, prior_mask = frame[None], measured, mask
    value = dict(frames=len(rows), now={k: float(np.mean([r["now"][k] for r in rows]))
                                       for k in rows[0]["now"]})
    if not full:
        return value
    if sample is not None:
        sample_image(sample.with_suffix(".png"), views)
        atomic_npz(sample, **views)
    delays = [r for r in rows if "late" in r]
    ablations = [r for r in delays if "late_without_new_evidence" in r]
    by_bin = []
    features = np.concatenate(groups, axis=1)
    for ids in np.array_split(np.argsort(features[0], kind="stable"), 4):
        by_bin.append(dict(dispersion=float(features[0, ids].mean()),
                           error=float(features[1, ids].mean()), count=len(ids)))
    warm = rows[1:]
    steady = rows[5:] or warm
    return dict(**value, wall_s=time.perf_counter() - started, rows=rows,
                mean={k: float(np.mean([r["mean"][k] for r in rows])) for k in METRICS},
                late_delta={k: float(np.mean([r["late"][k] - r["now"][k] for r in delays])) for k in METRICS},
                late_mean_delta={k: float(np.mean([r["late_mean"][k] - r["mean"][k] for r in delays])) for k in METRICS},
                new_evidence_delta={k: float(np.mean([r["late"][k] - r["late_without_new_evidence"][k]
                                                     for r in ablations])) for k in METRICS} if ablations else None,
                angle_coverage=len({line for r in rows for line in r["lines"]}),
                dispersion_bins=by_bin, crps=float(np.mean([r["line_crps"] for r in rows[:-1]])),
                unseen_angle_crps=float(np.mean([r["line_crps_previously_unseen_angles"] for r in rows[:-1]])),
                cold_action_s=rows[0]["action_s"], cold_display_s=rows[0]["display_s"],
                warm_action=statistics([r["action_s"] for r in warm]),
                warm_display=statistics([r["display_s"] for r in warm]),
                steady_action=statistics([r["action_s"] for r in steady]),
                steady_display=statistics([r["display_s"] for r in steady]),
                late_read_increment_s=float(np.mean([r["late_read_increment_s"] for r in delays])),
                projection_pre_mae=float(np.mean([r["pre_projection_observed_mae"] for r in rows])),
                projection_post_max=max(r["now"]["observed_max_error"] for r in rows))
