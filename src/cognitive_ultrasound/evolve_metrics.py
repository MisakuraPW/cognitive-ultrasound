"""Metrics shared between the isolated Torch and CASL processes."""

import numpy as np


def matches(a, b):
    if (
        a.shape != b.shape
        or a.dtype != bool
        or b.dtype != bool
        or a.ndim != 2
        or a.shape[1] != 112
        or not (np.all(a.sum(1) == 14) and np.all(b.sum(1) == 14))
    ):
        raise ValueError("bad 14-line action set")
    # Monotone interval matching is maximum-cardinality for radius one.
    counts = []
    for x, y in zip(a, b):
        i = j = hits = 0
        u = np.flatnonzero(x).tolist()
        v = np.flatnonzero(y).tolist()
        while i < 14 and j < 14:
            if abs(u[i] - v[j]) <= 1:
                i += 1
                j += 1
                hits += 1
            elif u[i] < v[j]:
                i += 1
            else:
                j += 1
        counts.append(hits)
    return dict(
        exact=float((a & b).sum(1).mean()),
        neighbor=float(np.mean(counts)),
        sorted_distance=float(abs(np.nonzero(a)[1] - np.nonzero(b)[1]).mean()),
    )


def coverage(m):
    rows = {}
    for k in (4, 16):
        if len(m) < k:
            continue
        seen = np.lib.stride_tricks.sliding_window_view(m, k, axis=0).any(-1)
        hood = seen.copy()
        hood[:, 1:] |= seen[:, :-1]
        hood[:, :-1] |= seen[:, 1:]
        rows[f"angles{k}"] = float(seen.sum(1).mean())
        rows[f"blind{k}"] = float((~hood).sum(1).mean())
    return rows


def points(n):
    if n < 10:
        raise ValueError("shorter than locked minimum")
    return np.linspace(3, min(n - 1, 24), 4, dtype=int).tolist()
