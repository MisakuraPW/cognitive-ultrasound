"""No training of the deployed system. Compute-node entry point."""
import json
import os
import sys
from pathlib import Path
import time
import torch

from cognitive_ultrasound.field_mechanism import write_json


def main(task):
    out=Path(os.environ["P33_FOLDER"])
    root=Path(os.environ["P33_ROOT"])
    data=Path(os.environ["P33_DATA"])
    d=torch.device("cuda:0")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(81133)
    t0=time.monotonic()
    args=dict(task=task,job=os.environ["SLURM_JOB_ID"],revision=os.environ["P33_REV"],
              device=torch.cuda.get_device_name(),torch=str(torch.__version__),
              precision=("fp32, tf32 disabled" if not task.startswith('cine-')
                         else "native autocast BF16, complex64, tf32 disabled"),protocol="path33-v1")
    print(json.dumps(args),flush=True)
    write_json(out/"plan.json",args)
    if task=="echo":
        from .echo import main as fn
    elif task=="roll":
        from .roll import main as fn
    elif task.startswith("cine-"):
        from .cine import main as fn
    else:
        raise ValueError(task)
    result=fn(out,root,data,d)
    args.update(result=result,elapsed=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated())
    write_json(out/"ok.json",args)
    print("COMPLETE",task,args["elapsed"],flush=True)


if __name__=="__main__":
    main(sys.argv[1])
