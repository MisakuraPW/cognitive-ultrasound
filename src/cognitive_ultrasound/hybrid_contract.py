"""Common observation and cohort contract for the CASL/flow hybrid."""
import hashlib
from pathlib import Path

import h5py
import numpy as np

from .acceleration_cohort import FOLDS, lock_cohort
from .config import ROOT
from .preparation.common import read_frames, read_json

BASE_JOB = 1871404
FLOW_JOB = 1909349
BUDGET = 14
FRAMES = 64
PILOT_CASES = 2
PILOT_FRAMES = 8
SEQUENCE_STEPS = 2
METRICS = ("psnr", "ssim", "mae", "unobserved_mae")


def cohort():
    value = lock_cohort(ROOT / "configs/acceleration_core.yaml", ROOT / "configs/splits/split.yaml")
    if [len(value["cases"][r]) for r in FOLDS] != [1024, 128, 128] or value["frames"] != FRAMES:
        raise ValueError("Expected locked 1024/128/128 cohort, at most 64 frames")
    return value


def official_seed(seed, name):
    return int.from_bytes(hashlib.sha256((str(seed) + name).encode()).digest()[:4], "little")


def case_file(out, role, name):
    return out / role / Path(name).with_suffix(".npz")


def truth(data, role, name, cap=FRAMES):
    fold = FOLDS[role]
    with h5py.File(data / fold / name) as f:
        count = min(cap, len(f["data/image"]))
    if count < 2:
        raise ValueError(f"Expected at least two frames: {name}")
    return read_frames({"data_root": data}, fold, name, count)


def sample(frame, action):
    if action.shape != (112,) or action.dtype != bool or action.sum() != BUDGET:
        raise ValueError("Expected fourteen distinct acquired angles")
    return np.where(action[None, :, None], frame, np.float32(0))


def rotation(initial, index):
    # Preserve the common cold start. Then shift its start angle by one per frame.
    return np.roll(initial, index)


def archive(jobs, locked):
    parent = jobs / f"accel-core-test-{BASE_JOB}"
    if read_json(parent / "cohort.json") != locked:
        raise ValueError("Official benchmark has a different case lock")
    candidates = sorted(parent.glob("benchmark*"))
    for folder in candidates:
        cfg = folder / "config.json"
        status = folder / "status.json"
        if not cfg.is_file() or not status.is_file() or read_json(status)["status"] != "completed":
            continue
        config = read_json(cfg)
        manifest = read_json(folder / "manifest.json")
        if manifest["cases"] == locked["cases"]["test"] and config["frames"] == FRAMES and (
            folder / "official/closed_loop"
        ).is_dir():
            return folder, config
    raise FileNotFoundError("Verified native 1871404 benchmark is required")
