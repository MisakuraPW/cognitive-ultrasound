"""Archive only completed SEU jobs. Run under the job lock, after all writers exit."""
import argparse
import hashlib
import json
import os
import re
import stat
import tarfile
import tempfile
import zipfile
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or path.resolve() != path:
        raise ValueError(f"Not a private regular file: {path}")
    return s.st_ino, s.st_size, s.st_mtime_ns


def eligible(key):
    p = Path(key)
    if p.is_absolute() or ".." in p.parts or "\\" in key or p.as_posix() != key:
        return False
    return bool(re.fullmatch(r"test-cases/\d{4}\.json", key) or
                (len(p.parts) > 1 and p.parts[0] in ("runtime", "run") and p.suffix == ".py"))


def verify(z):
    sums = json.loads(z.read("SHA256.json"))
    if not sums or len(z.namelist()) != len(sums) + 1:
        raise ValueError("Unexpected archive inventory")
    for k, v in sums.items():
        if not eligible(k) or digest(z.read(k)) != v:
            raise ValueError(f"Bad archive entry: {k}")
    return sums


def read_case(folder, name):
    folder = Path(folder)
    try:
        data = (folder / name).read_bytes()
    except FileNotFoundError:
        if folder.name != "test-cases" or not re.fullmatch(r"\d{4}\.json", name):
            raise
        k = "test-cases/" + name
        with zipfile.ZipFile(folder.parent / "records.zip") as z:
            data = z.read(k)
            if digest(data) != json.loads(z.read("SHA256.json"))[k]:
                raise ValueError(f"Bad archived case: {name}")
    return json.loads(data)


def expected_cases(root, done):
    raw = (root / "test.json").read_bytes()
    test = json.loads(raw)
    if (digest(raw) != done["test_sha256"] or
            digest((root / "test-cases.csv").read_bytes()) != test["case_sha256"] or
            not 0 < test["cases"] <= 10000):
        raise ValueError("Test receipt mismatch")
    result = {}
    for i in range(test["cases"]):
        key = f"test-cases/{i:04d}.json"
        path = root / key
        if path.exists():
            checked(path)
        case = read_case(path.parent, path.name)
        if (case["signature"] != test["signature"] or
                [(x["case"], x["mode"]) for x in case["rows"]] != [(i, "now"), (i, "late")]):
            raise ValueError(f"Unexpected case: {i}")
        result[key] = digest(path.read_bytes()) if path.exists() else None
    return result


def source_entries(root, source, sha):
    tar, folder = source
    if folder not in ("run", "runtime") or digest(tar.read_bytes()) != sha:
        raise ValueError("Run snapshot mismatch")
    result = {}
    with tarfile.open(tar) as t:
        for member in t:
            if member.isfile() and member.name.endswith(".py"):
                key = folder + "/" + member.name
                if not eligible(key) or key in result:
                    raise ValueError(key)
                result[key] = digest(t.extractfile(member).read())
    return result


def archive(root, marker="complete.json", source=None, sha=None):
    root = Path(root).resolve(strict=True)
    if marker not in ("ok.json", "complete.json", "summary.json"):
        raise ValueError(marker)
    checked(root / marker)
    done = json.loads((root / marker).read_bytes())
    if not isinstance(done, dict) or not done:
        raise ValueError("Missing completion receipt")
    expected = expected_cases(root, done) if "test_sha256" in done else {}
    if source:
        expected.update(source_entries(root, source, sha))
    if not expected:
        return 0
    dest = root / "records.zip"
    if dest.is_symlink():
        raise ValueError(dest)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=root, prefix=".packing-") as work:
            tmp = Path(work) / dest.name
            with zipfile.ZipFile(tmp, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
                for key, value in expected.items():
                    path = root / key
                    checked(path)
                    raw = path.read_bytes()
                    if digest(raw) != value:
                        raise ValueError(f"Changed source: {key}")
                    z.writestr(key, raw)
                z.writestr("SHA256.json", json.dumps(expected, sort_keys=True))
            with tmp.open("r+b") as f:
                os.fsync(f.fileno())
            with zipfile.ZipFile(tmp) as z:
                if verify(z) != expected:
                    raise ValueError("Bad inventory")
            # On Windows rename refuses to overwrite. On POSIX use link for that guarantee.
            if os.name == "nt":
                tmp.rename(dest)
            else:
                os.link(tmp, dest)
    if os.name == "posix":
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    with zipfile.ZipFile(dest) as z:
        sums = verify(z)
    if sums.keys() != expected.keys() or any(v and sums[k] != v for k, v in expected.items()):
        raise ValueError("Archive does not belong to this run")
    pending = {}
    for k in sums:
        p = root / k
        if p.exists():
            pending[p] = checked(p)
            if digest(p.read_bytes()) != sums[k]:
                raise ValueError(f"Changed after archiving: {p}")
    for p, stamp in pending.items():
        if checked(p) != stamp:
            raise ValueError(f"Concurrent change: {p}")
        p.unlink()
    return len(pending)


def restore(root):
    root = Path(root).resolve(strict=True)
    with zipfile.ZipFile(root / "records.zip") as z:
        sums = verify(z)
        for key in sums:
            p = root / key
            if p.resolve() != p or (p.exists() and digest(p.read_bytes()) != sums[key]):
                raise ValueError(f"Restore conflict: {p}")
        for key in sums:
            p = root / key
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("xb") as f:
                    f.write(z.read(key))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("pack", "restore", "verify"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--marker", default="complete.json")
    cli.add_argument("--snapshot", nargs=3, metavar=("TAR", "DIR", "SHA256"))
    args = cli.parse_args()
    if args.action == "restore":
        restore(args.root)
    elif args.action == "verify":
        with zipfile.ZipFile(args.root / "records.zip") as file:
            print("VERIFIED", len(verify(file)))
    else:
        options = {}
        if args.snapshot:
            tar_path, subdir, checksum = args.snapshot
            options.update(source=(Path(tar_path), subdir), sha=checksum)
        print("ARCHIVED", archive(args.root, args.marker, **options))
