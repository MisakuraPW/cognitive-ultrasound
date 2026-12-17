"""Integration tests with small synthetic, anonymous cluster receipts."""
import unittest
import tempfile
import json
from pathlib import Path

import numpy as np

from audit_replay import js, plan, sha, write_new, compare, grid, METRICS


class Audit(unittest.TestCase):
    arms = ["f0", "score", "v2"]

    def setUp(self):
        self.tree = tempfile.TemporaryDirectory()
        self.addCleanup(self.tree.cleanup)
        base = Path(self.tree.name)
        self.fast, self.audit, self.pre = (base/k for k in ("fast", "audit", "a"))
        self.lock = plan(self.pre, 12, 5, 17, self.arms)
        self.indices = js(self.pre / "indices.json")
        self.make(self.fast, 16)
        self.make(self.audit, 50)

    def make(self, d, k, wrong=False):
        d.mkdir(exist_ok=True)
        model = dict(count=12, arms=self.arms, warm_start=450, cohort="study", order="videos",
                     revision="abc", steps=[k])
        indices = list(range(12)) if k == 16 else self.indices
        if k == 50:
            model.update(indices=indices, indices_sha=self.lock["indices_sha"])
        text = "case,arm,steps,frames,mask_hash," + ",".join(METRICS) + "\n"
        for i in indices:
            for j, arm in enumerate(self.arms):
                numbers = (np.arange(4) + 1) * j * (i/12 + (k == 50)*.03)
                h = f"{(i*3+j+int(wrong)):016x}"
                text += f"{i},{arm},{k},31,{h}," + ",".join(map(str, numbers)) + "\n"
        names = {"model_run.json": json.dumps(model),
                 "analysis.tar.gz": "TEST", "cases.csv": text, "revision.txt": model["revision"],
                 "runtime.json": json.dumps(dict(identities={k:k for k in self.arms}))}
        for fn, data in names.items():
            (d / fn).write_text(data, encoding="utf-8")
        members = {f:sha(d/f) for f in names if f != "analysis.tar.gz"}
        receipt = dict(sha256=sha(d/"analysis.tar.gz"), members=members)
        (d/"analysis_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")

    def run_ready(self):
        return compare(self.pre, self.fast, self.audit)

    def test_exact(self):
        data = self.run_ready()
        self.assertEqual(len(data["rows"]), 12)
        d = data["rows"][0]
        self.assertAlmostEqual(d["shift"], .03)
        self.assertAlmostEqual(d["se"], 0.0)
        self.assertAlmostEqual(d["estimated_50"], 5.5/12+.03)
        self.assertFalse(data["rows"][-1]["positive_is_better"])

    def test_mask(self):
        self.make(self.audit, 50, wrong=True)
        with self.assertRaisesRegex(ValueError,"different measurement"):
            self.run_ready()

    def test_plan(self):
        with self.assertRaises(FileExistsError):
            plan(self.pre)
        (self.pre/"indices.json").write_text("[0, 1]")
        with self.assertRaisesRegex(ValueError,"plan changed"):
            self.run_ready()

    def test_digest(self):
        (self.fast/"cases.csv").write_text("joined")
        with self.assertRaisesRegex(ValueError,"digest"):
            self.run_ready()

    def test_indices(self):
        with self.assertRaises(ValueError):
            grid([], [0], ["f0"], 16)
        with self.assertRaises(ValueError):
            plan(self.pre / "invalid", 9, 10)


if __name__ == "__main__":
    unittest.main()
