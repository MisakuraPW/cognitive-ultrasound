"""Download the locked public OCMR fs or Open-H-RF Technion list, without credentials.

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
GROUPS = {"fs": ("OCMR/fs", 165, 74487984424),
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
        if self.group == "fs":
            return "https://ocmr.s3.amazonaws.com/data/" + self.file
        return ("https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/"
                + REV + "/technion/cardiac/data/" + self.file)


def records(name):
    with TABLE.open(encoding="utf-8-sig", newline="") as f:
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
            p.port not in (None, 443) or not (p.hostname in S3 or p.hostname == "huggingface.co"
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
    digest = file_sha(path)
    if r.group == "technion" and digest != r.tag:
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
                    if r.group == "fs" and now - last >= 90:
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
    def finish(r):
        digest = one(r, folder, args.bind_v4, args.verify)
        with LOCK:
            done[r.file] = dict(file=r.file, size=r.size, sha256=digest, source_tag=r.tag)
            print("OK", len(done), len(items), r.file, sum(i['size'] for i in done.values()),
                  round(time.monotonic()-start, 2), flush=True)
    # Distinguish unavailable source from an individual interrupted object.
    next_new = next((r for r in items if not (folder / r.file).exists()), None)
    if group == "fs":
        # Start independent files immediately, protect each with its own S3 ETag.
        # Finish the largest files first to avoid a multi-GB straggler.
        next_new = None
        items.sort(key=lambda r: (not (folder / (r.file + ".part")).exists(), -r.size))
    if next_new is not None and not args.verify:
        finish(next_new)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(finish, r) for r in items if r is not next_new or args.verify]
        for f in as_completed(pending):
            f.result()
    assert len(done) == len(items)
    receipt = dict(group=group, count=len(done), bytes=sum(r.size for r in items),
                   sources=[done[r.file] for r in records(group)], table_sha256=file_sha(TABLE))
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
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4, 8, 12, 16, 20), default=4)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--bind-v4")
    run(p.parse_args())
