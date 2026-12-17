import numpy as np
import pytest
from dataclasses import dataclass
from types import SimpleNamespace
from copy import deepcopy
from cognitive_ultrasound.belief_response import stimuli, run_case, metrics, TIMES


def test_inputs():
    m = np.ones((112,112), np.float32)
    mask = np.arange(112)%8==3
    y = m[...,None]*mask[None,:,None]*3
    z,h,v,a,b = stimuli(m,y,mask)
    np.testing.assert_array_equal(v,y)
    np.testing.assert_array_equal(v+z,h*2)
    np.testing.assert_array_equal(a+b,h*2)
    assert (a!=z).sum()==(b!=z).sum()==112*7
    with pytest.raises(ValueError):
        stimuli(m,y+1,mask)


@dataclass
class State:
    seed: object
    posterior_samples: object
    measurement_buffer: object


class Fake:
    def __init__(self):
        self.jax = SimpleNamespace(random=SimpleNamespace(fold_in=lambda k,v:k+v),numpy=np)
        self.adapter = self
        self.state = State(np.array([42]),np.zeros((2,112,112,3),np.float32),
                           SimpleNamespace(buffer=np.zeros((112,112,3),np.float32)))
    def clone(self):
        return deepcopy(self.state)
    def restore(self,cold):
        pass
    def current(self):
        return np.arange(112)%8==0
    def arrays(self):
        return dict(resume_seed=self.state.seed,resume_buffer=self.state.measurement_buffer.buffer,
                    resume_posterior_samples=self.state.posterior_samples)
    def step(self,u,mask,collect_action):
        s = self.state
        s.seed = s.seed+1
        s.measurement_buffer.buffer = np.concatenate([s.measurement_buffer.buffer[...,1:],u],-1)
        s.posterior_samples = np.stack([np.repeat(u,3,axis=-1)]*2)
        return None,mask,None,None


def test_restore_and_decompose():
    f = Fake()
    x = np.arange(25,dtype=np.float32)[:,None,None,None]*np.ones((25,112,112,1),np.float32)
    z = run_case(f,x,{"next_mask":f.current()},lambda t:t.mean((1,2)))
    assert f.state.seed==42+24
    np.testing.assert_array_equal(z["keys"][:,0,0],np.array(TIMES)+41)
    np.testing.assert_array_equal(z["prior"][:,0,0],np.array(TIMES)-1)
    res = metrics(z,np.eye(112)*.9)
    g = res["full"]
    assert g["d_gain"]==pytest.approx(.99)
    assert g["mid"]==g["split"]==g["interaction"]==g["baseline"]==0
    assert g["response"]==1 and g["r_seed_cos"]==pytest.approx(1)
    assert res["decision"]["seed_real_lines"]==14

def test_weight_endpoints():
    from cognitive_ultrasound.belief_response import compare_weights, configure
    class Net:
        def __init__(self,x):
            self.w = [np.full((3,2),x,dtype='float32')]
        def get_weights(self):
            return self.w
        def set_weights(self,w):
            self.w = [v.copy() for v in w]
    model = SimpleNamespace(ema_network=Net(1),network=Net(2))
    stats = compare_weights(model.ema_network.w,model.network.w)
    assert configure(model,False,stats)['inference']==stats['ema']
    assert configure(model,True,stats)['inference']==stats['raw']
    with pytest.raises(ValueError):
        configure(model,True,stats)
    class Alt(Fake):
        def step(self,*args,**kwargs):
            out = super().step(*args,**kwargs)
            self.state.posterior_samples = self.state.posterior_samples+.25
            return out
    f = Fake()
    x = np.arange(25,dtype=np.float32)[:,None,None,None]*np.ones((25,112,112,1),np.float32)
    z = run_case(f,x,{"next_mask":f.current()},lambda t:t.mean((1,2)),Alt())
    res = metrics(z,np.eye(112)*.9)
    assert res["full"]["r_weight_msd"]==0
    assert res["full"]["d_weight_msd"]==.25**2
    assert res["decision"]["weight_real_lines"]==14
