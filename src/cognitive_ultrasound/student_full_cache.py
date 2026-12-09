"""Case-pool sampling and RAM-bounded prefetch for the compressed teacher corpus."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import copy
from functools import lru_cache
import os
from pathlib import Path
from threading import Lock
import time

import numpy as np
import psutil
import torch

from .preparation.common import read_json
from .sequence_belief_train import seed_for
from .student_clips import ClipCorpus, update_model
from .student_protocol import CLIP_FIELDS, artifact


def memory_limit():
    candidates = [psutil.virtual_memory().available]
    for name, cpus in (
        ("SLURM_MEM_PER_NODE", 1),
        ("SLURM_MEM_PER_CPU", int(os.environ.get("SLURM_CPUS_PER_TASK", 1))),
    ):
        limit = os.environ.get(name, "")
        if limit.isdigit() and int(limit) > 0:
            candidates.append(int(limit) * cpus * 2**20)
    cgroups = Path("/proc/self/cgroup")
    if cgroups.is_file():
        for line in cgroups.read_text().splitlines():
            parts = line.split(":", 2)
            if parts[:2] == ["0", ""]:
                directory = Path("/sys/fs/cgroup") / parts[2].lstrip("/")
                for ancestor in (directory, *directory.parents):
                    key = ancestor / "memory.max"
                    if key.is_file() and key.read_text().strip().isdigit():
                        candidates.append(int(key.read_text().strip()))
                    if ancestor == Path("/sys/fs/cgroup"):
                        break
    return min(4 * 2**30, min(candidates) // 3)


class FullClipCorpus(ClipCorpus):
    def __init__(self, teacher, contract, *, byte_cap=None):
        super().__init__(teacher, contract)
        self.pool = contract["pool_cases"]
        self.batch_size = self.config["batch"]
        if (
            not self.batch_size <= self.pool <= len(self.names)
            or self.pool % self.batch_size
        ):
            raise ValueError("Case pool must be a multiple of batch size")
        self.cap = memory_limit() if byte_cap is None else byte_cap
        spans = [
            len(self.names[i : i + self.pool])
            for i in range(0, len(self.names), self.pool)
        ]
        self.boundaries = np.cumsum(
            [0] + [4 * ((n + self.batch_size - 1) // self.batch_size) for n in spans]
        )
        self.cache = OrderedDict()
        self.pending = {}
        self.lock = Lock()
        self.counters = dict(
            requests=0,
            hits=0,
            wait_s=0.0,
            decode_s=0.0,
            decode_bytes=0,
            live_bytes=0,
            peak_bytes=0,
        )
        self.executor = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="teacher")
            if self.cap
            else None
        )

    @lru_cache(maxsize=2)
    def order(self, epoch):
        rng = np.random.default_rng(
            seed_for(self.config["seed"], "full-case-order", epoch)
        )
        return rng.permutation(self.names).tolist()

    @lru_cache(maxsize=8)
    def pool_order(self, epoch, pool_index, pass_id):
        order = self.order(epoch)
        cases = order[pool_index * self.pool : (pool_index + 1) * self.pool]
        rng = np.random.default_rng(
            seed_for(self.config["seed"], "full-pool-pass", epoch, pool_index, pass_id)
        )
        return rng.permutation(cases).tolist()

    def plan(self, update):
        epoch, step = divmod(update, int(self.boundaries[-1]))
        i = int(self.boundaries.searchsorted(step, side="right") - 1)
        pass_size = int((self.boundaries[i + 1] - self.boundaries[i]) // 4)
        pass_id, pos = divmod(step - int(self.boundaries[i]), pass_size)
        order = self.pool_order(epoch, i, pass_id)
        names = order[pos * self.batch_size : (pos + 1) * self.batch_size]
        # Fill the final incomplete batch without dropping cases or duplicating a case within the batch.
        if len(names) < self.batch_size:
            complement = order if len(order) >= self.batch_size else self.order(epoch)
            names = (
                names
                + [name for name in complement if name not in names][
                    : self.batch_size - len(names)
                ]
            )
        rng = np.random.default_rng(
            seed_for(self.config["seed"], "full-clip-time", update)
        )
        return [
            (name, int(rng.integers(self.count[name] - self.length + 1)))
            for name in names
        ]

    def decode(self, name):
        started = time.perf_counter()
        path = artifact(self.teacher, "teacher", "train", name)
        receipt = read_json(path.with_suffix(".json"))
        if receipt["case"] != name or receipt["count"] != self.count[name]:
            raise ValueError(f"Committed teacher identity changed: {name}")
        with np.load(path, allow_pickle=False) as z:
            obj = {field: z[field] for field, _, _ in CLIP_FIELDS}
        for field, dtype, shape in CLIP_FIELDS:
            if obj[field].shape != (self.count[name], *shape) or obj[
                field
            ].dtype != np.dtype(dtype):
                raise ValueError(f"Unexpected teacher field {field}: {name}")
        elapsed = time.perf_counter() - started
        size = sum(a.nbytes for a in obj.values())
        with self.lock:
            self.counters["decode_bytes"] += path.stat().st_size
            self.counters["decode_s"] += elapsed
            if self.cap >= size and name not in self.cache:
                while self.counters["live_bytes"] + size > self.cap:
                    _, (_, n) = self.cache.popitem(last=False)
                    self.counters["live_bytes"] -= n
                self.cache[name] = (obj, size)
                self.counters["live_bytes"] += size
                self.counters["peak_bytes"] = max(
                    self.counters["peak_bytes"], self.counters["live_bytes"]
                )
        return obj

    def prefetch(self, update):
        if self.executor is None:
            return
        with self.lock:
            # Bound queued futures. Already-running reads are allowed to finish.
            for n in list(self.pending):
                if self.pending[n].done():
                    self.pending[n].result()
                    del self.pending[n]
            if self.pending:
                return
            for name, _ in self.plan(update):
                if name not in self.cache:
                    self.pending[name] = self.executor.submit(self.decode, name)

    def window(self, name, start):
        tick = time.perf_counter()
        with self.lock:
            self.counters["requests"] += 1
            hit = self.cache.get(name)
            future = self.pending.get(name)
            if hit is not None:
                self.cache.move_to_end(name)
                self.counters["hits"] += 1
        case = (
            hit[0]
            if hit
            else future.result() if future is not None else self.decode(name)
        )
        # Copy the short slice so training does not retain evicted whole cases.
        out = {
            key: value[start : start + self.length].copy()
            for key, value in case.items()
        }
        with self.lock:
            self.counters["wait_s"] += time.perf_counter() - tick
        return out

    def statistics(self):
        with self.lock:
            return dict(
                **self.counters,
                byte_cap=self.cap,
                rss_bytes=psutil.Process().memory_info().rss,
            )

    def coverage(self, updates):
        """Count distinct supervised physical frames from the immutable sampling plan."""
        warmup = self.config["warmup"]
        visits = {name: np.zeros(n, dtype=bool) for name, n in self.count.items()}
        for update in range(updates):
            for name, start in self.plan(update):
                visits[name][start + warmup + 1 : start + self.length] = True
        used = {name: int(seen.sum()) for name, seen in visits.items()}
        by_length = sorted(self.names, key=lambda name: (self.count[name], name))
        quartiles = [
            dict(
                cases=len(names),
                unique_supervised_frames=sum(used[name] for name in names),
                corpus_frames=sum(self.count[name] for name in names),
            )
            for names in np.array_split(by_length, 4)
            if len(names)
        ]
        unique = sum(used.values())
        return dict(
            unique_cases=sum(n > 0 for n in used.values()),
            corpus_cases=len(used),
            unique_supervised_frames=unique,
            corpus_frames=sum(self.count.values()),
            length_quartiles=quartiles,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
        # The method caches keep references to the corpus instance.
        self.order.cache_clear()
        self.pool_order.cache_clear()


def calibrate(teacher, contract, active, model, device):
    plans = list(range(8)) + list(range(8))

    def run(corpus):
        trial = copy.deepcopy(model)
        optimizer = torch.optim.AdamW(
            trial.parameters(), lr=corpus.config["learning_rate"]
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for i in plans:
            update_model(trial, optimizer, corpus, i, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        return dict(
            **corpus.statistics(),
            updates=len(plans),
            seconds=elapsed,
            updates_per_s=len(plans) / elapsed,
        )

    with FullClipCorpus(teacher, contract, byte_cap=0) as direct:
        baseline = run(direct)
    # Use a separate cache so no fixed diagnostic sample survives into training.
    with FullClipCorpus(teacher, contract, byte_cap=active.cap) as candidate:
        bounded = run(candidate)
    return dict(
        direct=baseline,
        bounded=bounded,
        purpose="same clips and copied starting weights, repeated reads and real updates; OS page cache not flushed",
    )
