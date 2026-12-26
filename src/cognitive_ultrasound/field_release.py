"""Ship the selected closed-loop network with its exact selection and training receipts.

The two public loaders need no teacher data, HDF5 video files or remote service.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import torch

from .field_model import Engine
from .field_test import Online
from .field_data import sha, load


def read(folder,name):
    if Path(folder).name == 'test-cases':
        from .job_archive import read_case
        return read_case(folder, name)
    return json.loads((Path(folder)/name).read_text(encoding="utf-8"))


def decision(folder):
    """Verify the registered comparison without loading test metrics."""
    from .field_choice import rank
    result=read(folder,"result.json")
    end=read(folder,"complete.json")
    vote=rank(result["values"])
    if any(result[k]!=v for k,v in vote.items()):
        raise ValueError("inconsistent validation decision")
    winner=vote["winner"]["variant"]
    if end["winner"]!=winner:
        raise ValueError("missing validation lock")
    record=result["registered"]
    if hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()!=end["stamp"]:
        raise ValueError("wrong definition of the common validation stream")
    src=record["sources"][winner]
    if not re.fullmatch(winner+r"-s[1-9]\d*-[1-9]\d*",src["folder"]):
        raise ValueError("unexpected directory for selected checkpoint")
    return winner,src,record["common"]["fold"]


def verify_source(folder,selection):
    mode,src,index=selection
    protocol=read(folder,"protocol.json")
    signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    locked=read(folder,"locked.json")
    if (protocol["mode"]!=mode or protocol["index"]!=index
            or not src["folder"].startswith(f"{mode}-s{protocol['seed']}-")
            or any(protocol[key]!=v for key,v in dict(particles=4,cold=4,warm=2).items())
            or (Path(folder)/"revision.txt").read_text().strip()!=protocol["revision"]
            or src["signature"]!=signature or src["locked"]!=locked
            or locked["sha256"]!=sha(Path(folder)/"best.pt")):
        raise ValueError("unmatched training protocol or model weights")
    return protocol


def load_model(folder,device="cpu"):
    """Return an FP32 Engine for follow-on experiments. No RNG is consumed."""
    folder=Path(folder)
    selection=decision(folder)
    verify_source(folder,selection)
    mode,src,_=selection
    cp=load(folder/"best.pt")
    if (cp["signature"]!=src["signature"] or
            any(cp[k]!=src["locked"][k] for k in ("epoch","selection"))):
        raise ValueError("incorrect checkpoint metadata")
    with torch.random.fork_rng(devices=[]):
        model=Engine(mode)
    model.load_state_dict(cp["net"],strict=True)
    if not all(torch.isfinite(a).all() for a in model.parameters()):
        raise ValueError("nonfinite model weights")
    if torch.device(device).type=="cuda":
        for layer in model.modules():
            if isinstance(layer,torch.nn.Conv2d):
                layer.to(memory_format=torch.channels_last)
    return model.eval().to(device)


def export(choice,dest):
    """Create a small immutable release. Reusing a destination verifies, never replaces."""
    choice=Path(choice)
    dest=Path(dest)
    sel=decision(choice)
    source=choice.parent/sel[1]["folder"]
    verify_source(source,sel)
    if dest.exists():
        if decision(dest)!=sel or sha(choice/"result.json")!=sha(dest/"result.json"):
            raise FileExistsError(dest)
        load_model(dest)
        return dest
    dest.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        p=Path(tmp)/"bundle"
        p.mkdir()
        for folder,names in ((source,("best.pt","locked.json","protocol.json","revision.txt")),
                             (choice,("complete.json","result.json"))):
            for name in names:
                shutil.copyfile(folder/name,p/name)
        load_model(p)
        if dest.exists():raise FileExistsError(dest)
        os.rename(p,dest)
    return dest


class SparseStream:
    """One ongoing sequence per object. No dense frame is accepted as input."""
    @torch.no_grad()
    def __init__(self,folder,device="cpu",*,graph=False):
        self.device=torch.device(device)
        network=load_model(folder,self.device).requires_grad_(False)
        self.variant=network.flow.variant
        if not graph:
            self._api=Online(network,self.device)
            return
        if self.device.type!="cuda":raise ValueError("CUDA graph requires a GPU")
        # Warm-up and checking use an explicit, non-default stream and synthetic
        # acquisitions only. Never silently swap a failed graph for eager execution.
        from .field_test import check
        ready=torch.cuda.current_stream(self.device)
        s=torch.cuda.Stream(device=self.device)
        s.wait_stream(ready)
        with torch.cuda.device(self.device),torch.cuda.stream(s):
            self._api=Online(network,self.device,True)
            reference=Online(network,self.device)
            g=torch.Generator(device=self.device).manual_seed(9134)
            x=torch.rand((17,112,112),generator=g,device=self.device)*2-1
            check(self._api,reference,x)
            self._api.t=None
        ready.wait_stream(s)

    def reset(self,sequence_key,*,delay=False):
        if not isinstance(sequence_key,str) or not sequence_key:
            raise ValueError("give every video a reproducible local sequence key")
        self._api.reset(sequence_key,delay)

    @torch.no_grad()
    def plan(self):
        """Return 14 ordered column indices on the CPU, before seeing the next read."""
        return self._api.plan()

    @torch.no_grad()
    def receive(self,indices,values):
        """Pass [14,112] float32 values in plan order. Returns now and optional previous."""
        if (not isinstance(indices,torch.Tensor) or indices.device.type!="cpu"
                or indices.dtype!=torch.int64 or not isinstance(values,torch.Tensor)):
            raise ValueError("expected the plan tensor and a tensor of sparse reads")
        return self._api.receive(indices,values.to(self.device))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("choice",type=Path)
    p.add_argument("release",type=Path)
    args=p.parse_args()
    folder=export(args.choice,args.release)
    mode,src,_=decision(folder)
    print(json.dumps(dict(variant=mode,folder=str(folder),**src["locked"])))


if __name__=="__main__":
    main()
