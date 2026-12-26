"""Download locked public OCMR fs or Open-H-RF Technion and TU/e data without credentials.

The school entry uses one CPU-only Slurm task. On Windows --bind-v4 binds every
payload connection to the given local interface. Only a small anonymous HF HEAD
can use the system's normal route. Data never go through the configured proxy.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
import argparse
import csv
import hashlib
import ipaddress
import json
import os
import re
import threading
import time

import requests
from requests.adapters import HTTPAdapter


TABLE = Path(__file__).resolve().with_name("measurement_files.csv")
TUE = TABLE.with_name("tue_files.csv")
GROUPS = {"fs": ("OCMR/fs", 165, 74487984424),
          "tue": ("Open-H-RF/TUe", 12, 199180025844),
          "technion": ("Open-H-RF/Technion", 25, 14994636800)}
REV = "385b5b783dbbbff87dcc12c7af7a025ae39b5cd1"
CHUNK = 2**20
LOCK = threading.Lock()
S3 = ("ocmr.s3.us-east-2.amazonaws.com", "ocmr.s3-us-east-2.amazonaws.com",
      "ocmr.s3.amazonaws.com", "ocmr.s3.dualstack.us-east-2.amazonaws.com")


@dataclass(frozen=True)
class Record:
    group: str
    file: str
    size: int
    tag: str

    def source(self):
        if self.group == 'tue':
            return ("https://hf-mirror.com/datasets/nvidia/Open-H-RF/resolve/"
                    + REV + "/tue-cardiac/data/" + self.file)
        if self.group == "fs":
            return "https://ocmr.s3.amazonaws.com/data/" + self.file
        return ("https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/"
                + REV + "/technion/cardiac/data/" + self.file)


def records(name):
    with (TUE if name == "tue" else TABLE).open(encoding="utf-8-sig", newline="") as f:
        data = [Record(r["group"], r["file"], int(r["size"]), r["tag"])
                for r in csv.DictReader(f) if r["group"] == name]
    _, n, size = GROUPS[name]
    if len(data) != n or len({r.file for r in data}) != n or sum(r.size for r in data) != size:
        raise ValueError("unexpected manifest totals")
    for r in data:
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.h(?:df)?5", r.file) or r.size <= 0:
            raise ValueError("invalid record")
        if not re.fullmatch(r"[0-9a-f]{32}-[0-9]+" if name == "fs" else r"[0-9a-f]{64}", r.tag):
            raise ValueError("invalid ETag or SHA-256")
    return data


class BoundAdapter(HTTPAdapter):
    def __init__(self, ip):
        self.source_ip = str(ipaddress.IPv4Address(ip))
        super().__init__()

    def init_poolmanager(self, connections, maxsize, block=False, **kwargs):
        super().init_poolmanager(connections, maxsize, block=block,
                                 source_address=(self.source_ip, 0), **kwargs)


def transport(ip=None):
    s = requests.Session()
    s.trust_env = False
    s.headers.update({"Accept-Encoding": "identity"})
    if ip:
        s.mount("https://", BoundAdapter(ip))
    return s


def safe_asset(url):
    p = urlsplit(url)
    if (p.scheme != "https" or p.username or p.password or not p.hostname or
            p.port not in (None, 443) or not (p.hostname in S3 or p.hostname in ("huggingface.co", "hf-mirror.com")
                or p.hostname.endswith((".hf.co", ".huggingface.co")))):
        raise ValueError("unexpected download host")
    return url


def locate(r, bound, attempt=0):
    if r.group == "fs":
        index = (int(r.file.split("_")[1]) + attempt) % len(S3)
        return "https://" + S3[index] + "/data/" + r.file
    if r.group != "technion" or not bound:
        return r.source()
    # A public resolver may return a time-limited anonymous CDN address.
    # Do not persist that address. No data are fetched on this route.
    with requests.head(r.source(), timeout=(12, 22), allow_redirects=False) as h:
        if h.status_code == 200:
            return r.source()
        if h.status_code not in (301, 302, 303, 307, 308):
            raise RuntimeError("HEAD_%d" % h.status_code)
        if h.headers.get("X-Linked-Etag", "").strip('"') not in ("", r.tag):
            raise ValueError("published SHA changed")
        return safe_asset(h.headers["Location"])


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def check(path, r):
    if path.stat().st_size != r.size:
        raise ValueError("length mismatch")
    import h5py
    with h5py.File(path, "r") as f:
        if not len(f):
            raise ValueError("empty HDF5")
        if r.group == "fs" and ("dataset" not in f or "data" not in f["dataset"]):
            raise ValueError("unexpected ISMRMRD hierarchy")
    if r.group == 'fs' and '-' in r.tag:
        # Reproduce the official S3 multipart identifier as a transfer check.
        # SHA-256 is kept separately as a portable checksum for the local file.
        sha = hashlib.sha256()
        compound = hashlib.md5(usedforsecurity=False)
        n = 0
        with path.open('rb') as f:
            for data in iter(lambda: f.read(S3_PART), b''):
                sha.update(data)
                compound.update(hashlib.md5(data, usedforsecurity=False).digest())
                n += 1
        if "%s-%d" % (compound.hexdigest(), n) != r.tag:
            raise ValueError("S3 multipart content mismatch: " + r.file)
        return sha.hexdigest()
    digest = file_sha(path)
    if r.group in ("technion", "tue") and digest != r.tag:
        raise ValueError("SHA-256 mismatch")
    return digest


def transfer(session, r, url, path, attempt=0):
    start = path.stat().st_size if path.exists() else 0
    if start > r.size:
        raise ValueError("oversized part")
    if start == r.size:
        return
    headers = {}
    if start:
        headers["Range"] = "bytes=%d-" % start
    if r.group == "fs":
        headers["If-Match"] = '"' + r.tag + '"'
    for _ in range(4):
        with session.get(safe_asset(url), headers=headers, stream=True,
                         timeout=(15, 60), allow_redirects=False) as body:
            if body.status_code in (301, 302, 303, 307, 308):
                url = safe_asset(body.headers["Location"])
                continue
            if body.status_code not in (200, 206):
                raise RuntimeError("GET_%d" % body.status_code)
            if r.group == "fs" and body.headers.get("ETag", "").strip('"') != r.tag:
                raise ValueError("AWS version mismatch")
            if body.status_code == 206:
                expected = "bytes %d-%d/%d" % (start, r.size-1, r.size)
                if body.headers.get("Content-Range") != expected:
                    raise ValueError("Content-Range mismatch")
            elif start:
                raise ValueError("resume unsupported")
            size_header = body.headers.get("Content-Length")
            if size_header and int(size_header) != r.size - start:
                raise ValueError("payload size mismatch")
            received = start
            then = last = time.monotonic()
            with path.open("ab" if path.exists() else "xb") as f:
                for part in body.iter_content(128 * 1024 if r.group == "fs" else CHUNK):
                    if not part:
                        continue
                    if received + len(part) > r.size:
                        raise ValueError("payload too long")
                    f.write(part)
                    received += len(part)
                    now = time.monotonic()
                    if r.group in ("fs", "tue") and now - last >= 90:
                        kbps = (received-start)/(now-then)/1024
                        print("BYTES", r.file, received, r.size, round(kbps, 1), "KiB/s", flush=True)
                        last = now
                        if received < r.size and kbps < 56 and attempt < 3:
                            raise RuntimeError("slow_link_resume")
            if received != r.size:
                raise IOError("short read")
            return
    raise ValueError("excessive redirects")


def one(r, folder, ip, verify_only=False):
    target = folder / r.file
    part = folder / (r.file + ".part")
    if target.is_symlink() or part.is_symlink():
        raise ValueError("no symlinks")
    if target.exists() or verify_only:
        return check(target, r)
    with transport(ip) as session:
        for attempt in range(12):
            try:
                transfer(session, r, locate(r, ip, attempt), part, attempt)
                break
            except (requests.RequestException, RuntimeError, IOError) as error:
                if isinstance(error, OSError) and error.errno in (28, 122, 13):
                    raise
                kind = str(error) if type(error) is RuntimeError else type(error).__name__
                print("RETRY", r.file, attempt+1, kind, flush=True)
                if attempt == 11:
                    raise RuntimeError("network failed for " + r.file) from None
                time.sleep(min(2**attempt, 12))
    h = check(part, r)
    if target.exists():
        raise FileExistsError(target)
    part.rename(target)
    return h


# Sampled via S3 HeadObject(partNumber=1). The 165 published full-sampling objects
# have this multipart chunk length, which differs from 16 MiB.
S3_PART = 17_179_870


def piece_path(folder, r, start):
    return folder / (r.file + ".%012d.range" % start)


def checked_size(path, limit):
    if path.is_symlink():
        raise ValueError("unexpected symlink")
    if not path.exists():
        return 0
    size = path.stat().st_size
    if not path.is_file() or size > limit:
        raise ValueError("invalid part: " + path.name)
    return size


def range_jobs(folder, r, prefix):
    # A previous whole-object job can have stopped at an arbitrary byte.
    # Keep the prefix intact until the final assembled object passes validation.
    expected = (r.size + S3_PART - 1) // S3_PART
    if expected != int(r.tag.rsplit("-", 1)[1]):
        raise ValueError("unexpected multipart layout")
    start = prefix
    while start < r.size:
        end = min((1 + start // S3_PART) * S3_PART, r.size)
        yield (r, start, end, piece_path(folder, r, start))
        start = end


def s3_piece(session, r, first, end, path, url, add_bytes, attempt):
    pos = first + checked_size(path, end-first)
    if pos == end:
        return
    headers = {"If-Match": '"' + r.tag + '"', "Range": "bytes=%d-%d" % (pos, end-1)}
    with session.get(safe_asset(url), headers=headers, stream=True, timeout=(12, 48),
                     allow_redirects=False) as body:
        if body.status_code != 206:
            raise RuntimeError("S3_GET_%d" % body.status_code)
        if body.headers.get("ETag", "").strip('"') != r.tag:
            raise ValueError("unexpected S3 ETag")
        if body.headers.get("Content-Range") != "bytes %d-%d/%d" % (pos, end-1, r.size):
            raise ValueError("unexpected range")
        if int(body.headers.get("Content-Length", -1)) != end-pos:
            raise ValueError("unexpected length")
        start = time.monotonic()
        count = 0
        with path.open("ab" if path.exists() else "xb") as f:
            for data in body.iter_content(128 * 1024):
                if not data:
                    continue
                if pos + count + len(data) > end:
                    raise ValueError("oversized segment")
                f.write(data)
                count += len(data)
                add_bytes(len(data))
                seconds = time.monotonic() - start
                if (attempt < 3 and seconds >= 80 and pos+count < end
                        and count < 14*1024*seconds):
                    raise RuntimeError("slow_range")
        if pos+count != end:
            raise IOError("short range")


def assemble_fs(folder, r, prefix, jobs):
    import os
    import shutil
    target = folder / r.file
    scratch = folder / (r.file + ".assembling")
    old = folder / (r.file + ".part")
    if target.exists() or target.is_symlink() or scratch.is_symlink() or old.is_symlink():
        raise ValueError("unexpected target")
    files = [(old, prefix)] if old.exists() else []
    files.extend((p, end-start) for _, start, end, p in jobs)
    with scratch.open("wb") as out:
        for p, n in files:
            if checked_size(p, n) != n:
                raise ValueError("incomplete piece")
            with p.open("rb") as inp:
                shutil.copyfileobj(inp, out, 1024*1024)
        out.flush()
        os.fsync(out.fileno())
    digest = check(scratch, r)
    scratch.rename(target)
    # Only discard known transfer fragments once the corresponding final
    # object is readable and matches the published multipart ETag.
    for p, _ in files:
        p.unlink()
    return digest


def fs_ranges(folder, items, ip, workers, register):
    from concurrent.futures import FIRST_COMPLETED, wait
    prefix, chunks, remaining = {}, {}, {}
    tls = threading.local()
    clock = time.monotonic()
    count = [0]
    total = sum(r.size for r in items)
    failures = []
    def add(n):
        with LOCK:
            count[0] += n
    def fetch(job):
        r, first, end, path = job
        if not hasattr(tls, "session"):
            tls.session = transport(ip)
        for attempt in range(12):
            try:
                url = locate(r, ip, attempt + first // S3_PART)
                s3_piece(tls.session, *job, url, add, attempt)
                return r
            except (requests.RequestException, RuntimeError, IOError) as exc:
                if isinstance(exc, OSError) and exc.errno in (28, 122, 13):
                    raise
                reason = str(exc) if type(exc) is RuntimeError else type(exc).__name__
                print("RETRY_RANGE", r.file, first, attempt+1, reason, flush=True)
                if attempt == 11:
                    raise RuntimeError("retries exhausted") from None
                time.sleep(min(2**attempt, 10))
    by_size = sorted(items, key=lambda r: -r.size)
    # Confirm a small object early, then distribute each set of workers
    # across multiple large files. One stalled download cannot block the queue.
    ordered = [by_size[-1]] + by_size[:-1]
    for r in ordered:
        target = folder / r.file
        if target.is_symlink():
            raise ValueError("unexpected target")
        if target.exists():
            register(r, check(target, r))
            add(r.size)
            continue
        previous = checked_size(folder / (r.file + ".part"), r.size)
        prefix[r] = previous
        add(previous)
        chunks[r] = list(range_jobs(folder, r, previous))
        for _, first, end, path in chunks[r]:
            add(checked_size(path, end-first))
        remaining[r] = len(chunks[r])
        if not remaining[r]:
            register(r, assemble_fs(folder, r, previous, chunks[r]))
    initial = count[0]
    def jobs():
        # Round robin across objects with a small extra lane for the first one.
        active = [iter(chunks[r]) for r in ordered if chunks.get(r)]
        while active:
            group = active[:10]
            for it in group:
                v = next(it, None)
                if v is None:
                    active.remove(it)
                else:
                    yield v
    def report():
        n = count[0]; dt = max(0.01, time.monotonic()-clock)
        print("RANGE_PROGRESS", n, total, round((n-initial)/dt/1048576, 3), "MiB/s", round(dt, 1),
              "seconds", len(failures), "failed", flush=True)
    report()
    last = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = {pool.submit(fetch, job): job for job in jobs()}
        while queue:
            finished, _ = wait(queue, timeout=30, return_when=FIRST_COMPLETED)
            for f in finished:
                job = queue.pop(f)
                try:
                    r = f.result()
                except Exception as exc:
                    failures.append(job)
                    print("RANGE_ERROR", job[0].file, job[1], type(exc).__name__, flush=True)
                    if len(failures) > 12:
                        for task in queue:
                            task.cancel()
                        raise
                    continue
                remaining[r] -= 1
                if not remaining[r]:
                    register(r, assemble_fs(folder, r, prefix[r], chunks[r]))
            if time.monotonic()-last >= 55:
                report()
                last = time.monotonic()
    report()
    if failures or count[0] != total:
        raise IOError("resume incomplete ranges")



def run(args):
    group, root = args.source, Path(args.root).resolve()
    folder = root / GROUPS[group][0]
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if root not in folder.resolve().parents:
        raise ValueError("unsafe output")
    items = records(group)
    start = time.monotonic()
    done = {}
    print("BEGIN", group, len(items), args.workers, "verify" if args.verify else "fetch", flush=True)
    def register(r, digest):
        with LOCK:
            done[r.file] = dict(file=r.file, size=r.size, sha256=digest, source_tag=r.tag)
            print("OK", len(done), len(items), r.file, sum(i['size'] for i in done.values()),
                  round(time.monotonic()-start, 2), flush=True)
    def finish(r):
        register(r, one(r, folder, args.bind_v4, args.verify))
    # Distinguish unavailable source from an individual interrupted object.
    next_new = None if group == "tue" else next((r for r in items if not (folder / r.file).exists()), None)
    if group == "fs" and not args.verify:
        fs_ranges(folder, items, args.bind_v4, args.workers, register)
    else:
        if next_new is not None and not args.verify:
            finish(next_new)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = [pool.submit(finish, r) for r in items if r is not next_new or args.verify]
            for f in as_completed(pending):
                f.result()
    assert len(done) == len(items)
    receipt = dict(group=group, count=len(done), bytes=sum(r.size for r in items),
                   sources=[done[r.file] for r in records(group)], table_sha256=file_sha(TUE if group == "tue" else TABLE))
    target = folder / "verified.json"
    temp = folder / (".verified-%d.tmp" % os.getpid())
    with temp.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")
    if target.is_file() and json.loads(target.read_text(encoding="utf-8")) != receipt:
        raise ValueError("old verification record conflicts")
    temp.replace(target)
    print("FILES_VERIFIED", group, len(done), receipt["bytes"], file_sha(target), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", choices=tuple(GROUPS))
    p.add_argument("--root", required=True)
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4, 8, 12, 16, 20, 32, 48), default=4)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--bind-v4")
    run(p.parse_args())
