"""Freeze common F0 acquisition and belief inputs, then exit Torch before loading JAX."""

import sys
from pathlib import Path
import torch
import numpy as np
from .forecast_policy import (
    assets,
    old_masks,
    bind,
    committed,
    commit_array,
    read_json,
    trajectory,
    tensors,
    source,
    tick,
    normal,
    generator,
)
from .predict_core import depth_chart


@torch.no_grad()
def prepare(model, head, x, initial, name):
    z, m, lat = trajectory(model, x, initial, name, timed=True)
    rng = generator(x.device, name, "forecast")
    last = torch.cat([z[:1], z[:-1]]).mean(1)
    pred = []
    start = tick(x.device)
    for i in range(len(z) - 1):
        state = z[i : i + 1]
        pred.append(
            head(
                state, last[i : i + 1], m[i : i + 1], z.new_ones(1), normal(state, rng)
            )
        )
    prior = torch.cat([z[:1], *pred])
    seconds = tick(x.device) - start
    # Residual is computed only on revealed columns, using the predictive mean before assimilation.
    actual = depth_chart(torch.where(m[:, None], x, 0.0))
    delta = (actual - prior.mean(1)).abs().masked_fill(~m[:, None], 0.0).mean(1).sum(
        1
    ) / 14
    features = torch.stack(
        [
            z.std(1, unbiased=False).mean((1, 2)),
            delta,
            prior.std(1, unbiased=False).mean((1, 2)),
            (prior.mean(1) - z.mean(1)).abs().mean((1, 2)),
            z.mean(1).abs().mean((1, 2)),
        ],
        1,
    )
    if not torch.isfinite(prior).all():
        raise FloatingPointError(name)
    return dict(
        z=z.cpu().numpy(),
        prior=prior.cpu().numpy(),
        mask=m.cpu().numpy(),
        features=features.cpu().numpy(),
        action_s=np.array(lat),
        forecast_s=np.array(seconds),
    )


def main(out, data):
    teacher, v, root, device, model, head, names, run = assets(out, data)
    dev = v["cases"][:4]
    lock = dict(
        cases=names[:64],
        development=dev,
        p7=run,
        revision=(out / "revision.txt").read_text().strip(),
        gpu=torch.cuda.get_device_name(),
        cap=64,
        pilot=8,
    )
    bind(out, lock)
    for i, name in enumerate(dev + names[:64]):
        dest = out / "fm" / (name + ".npz")
        if committed(dest):
            continue
        start = tick(device)
        x, init = tensors(source(teacher, v, data, name, True), device)
        a = prepare(model, head, x[:64], init, name)
        if name not in dev:
            old = old_masks(root, name, run, device)[0][:64]
            if not np.array_equal(old.cpu().numpy(), a["mask"]):
                raise ValueError("F0 actions changed")
        commit_array(dest, a, case=name, run=run, seconds=tick(device) - start)
        if i % 8 == 0:
            print("LOCKED_FM", i + 1, name, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
