import os,tempfile,json,hashlib
from pathlib import Path
import numpy as np
from cognitive_ultrasound.localprobe_data import check
from cognitive_ultrasound.localprobe_fit import run

check()
with tempfile.TemporaryDirectory() as t:
    pwd=Path.cwd()
    os.chdir(t)
    try:
        rng=np.random.default_rng(11)
        for s in ['train','val','test']:
            np.savez(s+'.npz',x=rng.normal(0,.12,(3200,23)).astype('f'),n=np.full(100,32))
        Path('locked.json').write_text(json.dumps(dict(train=dict(main0=dict(cuts=[0,0,-.05,.05])))))
        Path('ready.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('.').glob('*')}))
        run(Path('.'),1,512)
        assert len(json.loads(Path('test.json').read_text()))==72
    finally:os.chdir(pwd)
