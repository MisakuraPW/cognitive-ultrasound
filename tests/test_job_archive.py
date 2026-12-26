import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from cognitive_ultrasound.job_archive import archive, digest, read_case, restore, verify


class JobArchiveTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.folder = self.root / "test-cases"
        self.folder.mkdir()
        self.paths = [self.folder / f"{i:04d}.json" for i in range(2)]
        for i, p in enumerate(self.paths):
            p.write_text(json.dumps(dict(signature="test", mask_bits="ff",
                rows=[dict(case=i, mode=k) for k in ("now", "late")])))
        (self.root / "best.pt").write_bytes(b"weight")
        (self.root / "test-cases.csv").write_bytes(b"csv")
        test = json.dumps(dict(cases=2, signature="test", case_sha256=digest(b"csv"))).encode()
        (self.root / "test.json").write_bytes(test)
        (self.root / "complete.json").write_text(json.dumps({"test_sha256": digest(test)}))
        self.z = self.root / "records.zip"

    def test_archive_read_restore_and_resume(self):
        data = [p.read_bytes() for p in self.paths]
        self.assertEqual(archive(self.root), 2)
        self.assertFalse(self.paths[0].exists())
        self.assertEqual(read_case(self.folder,"0000.json"),json.loads(data[0]))
        self.assertEqual(archive(self.root),0)
        self.paths[1].write_bytes(data[1])
        self.assertEqual(archive(self.root),1)
        restore(self.root)
        self.assertEqual([p.read_bytes() for p in self.paths],data)
        self.assertEqual((self.root / "best.pt").read_bytes(),b"weight")

    def test_unfinished(self):
        (self.root / "complete.json").unlink()
        with self.assertRaises(FileNotFoundError):
            archive(self.root)
        self.assertTrue(all(p.exists() for p in self.paths))

    def test_corrupt(self):
        self.z.write_bytes(b"invalid")
        with self.assertRaises(zipfile.BadZipFile):
            archive(self.root)
        self.assertTrue(all(p.exists() for p in self.paths))

    def test_conflicting_restore(self):
        archive(self.root)
        self.paths[1].write_text("new")
        with self.assertRaises(ValueError):
            restore(self.root)
        self.assertFalse(self.paths[0].exists())

    def test_partial(self):
        self.paths[1].unlink()
        with self.assertRaises(FileNotFoundError):
            archive(self.root)
        self.assertTrue(self.paths[0].exists())

    def test_mismatched_signature(self):
        self.paths[1].write_text('{"signature":"wrong"}')
        with self.assertRaises(ValueError):
            archive(self.root)
        self.assertFalse(self.z.exists())

    def test_snapshot_allowlist(self):
        tar = self.root / "source.tar"
        run = self.root / "run"
        run.mkdir()
        src = run / "example.py"
        src.write_bytes(b"original")
        with tarfile.open(tar,"w") as t:
            t.add(src, arcname="example.py")
        extra = run / "new.py"
        extra.write_bytes(b"added")
        args = dict(source=(tar,"run"), sha=digest(tar.read_bytes()))
        src.write_bytes(b"edited")
        with self.assertRaises(ValueError):
            archive(self.root, **args)
        self.assertTrue(all(p.exists() for p in self.paths))
        src.write_bytes(b"original")
        self.assertEqual(archive(self.root, **args),3)
        self.assertEqual(extra.read_bytes(),b"added")
        with zipfile.ZipFile(self.z) as z:
            self.assertEqual(len(verify(z)),3)
        restore(self.root)
        self.assertEqual(src.read_bytes(),b"original")
