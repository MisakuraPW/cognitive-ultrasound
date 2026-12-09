"""Run the selected student from a fresh CASL cold state without a teacher cache."""

import argparse
from pathlib import Path

import numpy as np

from .fast_belief.runner import configure, load
from .preparation.common import atomic_npz
from .provenance import sha256
from .student_flow import StudentFlow
from .student_protocol import archive_arrays, frames_for
from .student_train import acquire


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    for key in ("data", "cold", "weight", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    cold = archive_arrays(args.cold)
    case = str(cold["case"])
    frames = frames_for(args.data, str(cold.get("fold", "test")), case)
    if cold["resume_posterior_samples"].shape != (2, 112, 112, 3):
        raise ValueError("Expected a fresh 2-particle CASL cold state")
    mask = cold["mask"]
    initial = dict(
        seed=cold["seed"],
        mask=mask[None],
        posterior=cold["resume_posterior_samples"][..., -1][None],
        measurements=cold["measurement"][:, mask, 0].T[None],
    )
    device = configure(False, 3)
    model = StudentFlow(args.candidate, stable=True).to(device)
    model.load_state_dict(load(args.weight, device)["model"], strict=True)
    model.eval()
    stream = acquire(model, frames, initial, case, 2, device)
    atomic_npz(args.output, **stream, weight=np.asarray(sha256(args.weight)))


if __name__ == "__main__":
    main()
