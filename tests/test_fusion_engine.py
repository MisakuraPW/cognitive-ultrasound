from dataclasses import dataclass,replace
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
from cognitive_ultrasound.fusion_engine import group,vectorized,differences
from cognitive_ultrasound.hybrid_casl import Official


@jax.tree_util.register_dataclass
@dataclass
class Buffer:
    buffer:object


@jax.tree_util.register_dataclass
@dataclass
class State:
    measurement_buffer:object
    mask:object
    seed:object
    selected_lines:object
    posterior_samples:object
    saliency_map:object=None
    belief_distribution:object=None


def recover(y,s):
    v=s.posterior_samples*.5+y+s.mask[..., -1:]*.125
    return v,replace(s,posterior_samples=v,seed=s.seed+1)


class Adapter:
    agent=SimpleNamespace(recover=staticmethod(recover))

    def clone(self):
        return self.state

    def restore(self,a):
        self.state=State(Buffer(jnp.zeros((1,))),jnp.zeros((112,112,3)),jnp.array(a["seed"]),
                         jnp.zeros(112),jnp.zeros((112,112,1)))

    def force_lines(self,idx):
        m=jnp.zeros(112).at[idx].set(1)
        self.state=replace(self.state,mask=self.state.mask.at[...,-1].set(m),selected_lines=m)


def test_remainder_and_individual_state():
    e=Official.__new__(Official)
    e.jax=jax
    e.adapter=Adapter()
    f=vectorized(e)
    items=[]
    for i,n in enumerate((4,3,5)):
        x=np.random.default_rng(i).normal(size=(n,112,112,1)).astype("f")
        h=np.stack([(np.arange(112)+i+t)%8==0 for t in range(n)])
        items.append((i,"",x,dict(seed=i,prediction=x[0]),{"f0":h}))
    all_rows=group(e,f,items,"f0",4)[0]
    for i,row in enumerate(items):
        single=group(e,f,[row],"f0",1)[0][i]
        assert differences(single,all_rows[i])["bits"]
        all_rows[i]["seed"]=np.array(-1)
        assert not differences(single,all_rows[i])["tolerance"]
