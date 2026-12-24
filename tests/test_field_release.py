import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch
from cognitive_ultrasound.field_model import Engine, VARIANTS
from cognitive_ultrasound.field_data import sha
from cognitive_ultrasound.field_release import SparseStream, export, load_model
from cognitive_ultrasound.field_choice import rank


def signature(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True).encode()).hexdigest()


def save(p,o):
    p.write_text(json.dumps(o,sort_keys=True))


def make(root):
    c=root/"choice-s811-2"
    c.mkdir()
    a=root/"fresh-s811-1"
    a.mkdir()
    common=dict(card="test",node="cpu",runtime="eager",fold="example")
    rows=[dict(variant=k,**common,ms=1.,score=25.-i,resident_bytes=1)
          for i,k in enumerate(VARIANTS)]
    protocol=dict(index="example",mode="fresh",particles=4,cold=4,warm=2,seed=811,revision="stub")
    save(a/"protocol.json",protocol)
    (a/"revision.txt").write_text("stub\n")
    epoch=dict(epoch=10,selection=25.)
    s=signature(protocol)
    torch.save(dict(signature=s,net=Engine("fresh").state_dict(),**epoch),a/"best.pt")
    locked=dict(**epoch,sha256=sha(a/"best.pt"))
    save(a/"locked.json",locked)
    record=dict(common=common,sources={"fresh":dict(folder=a.name,signature=s,locked=locked)})
    save(c/"result.json",dict(registered=record,values=rows,**rank(rows)))
    save(c/"complete.json",dict(stamp=signature(record),winner="fresh"))
    return c


class ReleaseTest(unittest.TestCase):
    def test_use_independently(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            c=make(root)
            state=torch.random.get_rng_state()
            p=export(c,root/"out")
            self.assertEqual(export(c,p),p)
            api=SparseStream(p)
            self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
            with self.assertRaises(RuntimeError):api.plan()
            trace=[]
            for delayed in (False,True):
                api.reset("my local video",delay=delayed)
                for t in range(5):
                    ids=api.plan()
                    self.assertEqual(ids.shape,(14,))
                    data=torch.full((14,112),t*.02)
                    with self.assertRaises(ValueError):api.receive(ids,torch.zeros(112,112))
                    with self.assertRaises(RuntimeError):api.receive(ids.flip(0),data)
                    y,old=api.receive(ids,data)
                    self.assertTrue(torch.equal(y[:,ids],data.T))
                    self.assertEqual(old is not None,delayed and t>=2)
                    if old is not None:
                        self.assertTrue(torch.equal(old[:,trace[t-1][0]],trace[t-1][2].T))
                    if delayed:
                        self.assertTrue(torch.equal(y,trace[t][1]))
                        self.assertTrue(torch.equal(ids,trace[t][0]))
                    else:
                        trace.append((ids,y,data))
            self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
            with self.assertRaises(ValueError):SparseStream(p,graph=True)
            with (p/"best.pt").open("ab") as f:f.write(b"bad")
            with self.assertRaises(ValueError):load_model(p)
            with self.assertRaises(ValueError):export(c,p)

    def test_invalid_decision(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            c=make(root)
            data=json.loads((c/"result.json").read_text())
            data["values"][4]["score"]=100.
            save(c/"result.json",data)
            with self.assertRaises(ValueError):export(c,root/"out")
            self.assertFalse((root/"out").exists())
