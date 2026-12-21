import numpy as np
import torch
import pytest
from cognitive_ultrasound.rb_extend import rate,update,optimizer,verify_updates,Reader


def test_patience():
    rates=[rate(i) for i in range(73,193)]
    assert np.all(np.diff(rates)<0) and np.allclose([rates[0],rates[-1]],[2e-4,1e-5])
    st=dict(best=1.,anchor=1.,bad=0)
    assert update(st,1.004,73) and st["bad"]==1
    assert update(st,1.006,74) and st["bad"]==0
    for i in range(16):assert not update(st,.9,75+i)
    assert st["bad"]==16 and st["epoch"]==74


def test_adamw():
    torch.set_num_threads(2)
    model=Reader("bfmem")
    opt=optimizer(model)
    for p in model.parameters():p.grad=torch.ones_like(p)
    opt.step()
    verify_updates(model,opt.state_dict(),1)
    with pytest.raises(ValueError):verify_updates(model,opt.state_dict(),2)
