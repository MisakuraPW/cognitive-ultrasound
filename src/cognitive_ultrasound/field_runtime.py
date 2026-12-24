"""Pick a measured execution path, keeping the statistical batch and TBPTT fixed."""
import gc
import time

import torch

from .field_data import BATCH,SPAN,log
from .field_steps import Runner, sample, copy_group, clone_group, assert_close, flatten, Sample


def split(q,i,size):
    return Sample(q.x[:,i:i+size],q.remaining[i:i+size],q.noise[:,i:i+size],
                  q.picks[:,i:i+size],q.tau[:,i:i+size],q.exploration[:,i:i+size])


def benchmark(fn, args):
    for _ in range(2):
        fn(*args)
    torch.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(4):
        fn(*args)
    torch.cuda.synchronize()
    return 1000*(time.perf_counter()-start)/4


def calibrate_runner(net,fit,cold,inputs,allow_graph):
    engine=Runner(net,fit,True)
    a=inputs[0]
    eager_ms=benchmark(engine.eager,a)
    record=dict(fit=fit,cold=cold,eager_ms=eager_ms,execution="eager")
    if not allow_graph:
        record["reason"]="memory reserve"
        return engine,record
    try:
        engine.capture(*a)
        # Independent second input and repeat detect stale inputs, gradient
        # accumulation, cross-block buffer aliasing and wrong branch capture.
        for j in (1,0):
            args=inputs[j]
            ref=flatten(engine.eager(*args))
            if fit:
                grads=[p.grad.detach().clone() for p in engine.params]
            actual=flatten(engine(*args))
            assert_close(ref,actual)
            if fit:
                assert_close(grads,[p.grad for p in engine.params])
        graph_ms=benchmark(engine,a)
        record.update(graph_ms=graph_ms,speedup=eager_ms/graph_ms,checked=True)
        if graph_ms<eager_ms:
            record["execution"]="graph"
        else:
            engine=Runner(net,fit,True)
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError,AssertionError,ValueError) as e:
        record["reason"]=str(e)[:600]
        log("GRAPH_REJECTED",**record)
        engine=Runner(net,fit,True)
    return engine,record


def configure_size(net,x,l,micro):
    runtime={}
    logs=[]
    torch.cuda.reset_peak_memory_stats()
    for fit in (True,False):
        net.train(fit)
        cold=[]
        warm=[]
        for j in (0,1):
            q=sample(x[:SPAN+2,:micro],l[:micro],net.flow.d,525+j,fit,.25,probe=hasattr(net,'stage'))
            start=(q,None,None)
            cold.append(start)
            _,b,s=Runner(net,fit,True).eager(*start)
            w=sample(x[SPAN:2*SPAN+2,:micro],l[:micro]-SPAN,net.flow.d,822+j,fit,.25,probe=hasattr(net,'stage'))
            warm.append((w,b,s))
        net.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        used=torch.cuda.memory_allocated()
        peak=torch.cuda.max_memory_allocated()
        free=torch.cuda.mem_get_info()[0]
        if fit and (peak-used)*1.1+(2<<30)>free:
            raise torch.cuda.OutOfMemoryError("leave room for the largest real video and optimiser")
        for is_cold,inputs in ((False,warm),(True,cold)):
            # Warm chunks account for the bulk of training. If a second graph
            # might not fit, execute cold chunks eagerly with the same batch.
            allow=not fit or not is_cold or torch.cuda.mem_get_info()[0]>(peak-used)*1.2+(2<<30)
            r,stats=calibrate_runner(net,fit,is_cold,inputs,allow)
            net.zero_grad(set_to_none=True)
            runtime[fit,is_cold]=r
            logs.append(stats)
            log("PROFILE",micro=micro,**stats)
    net.zero_grad(set_to_none=True)
    net.train()
    return Runtime(runtime,micro),dict(micro=micro,passes=logs,
                                       peak_mb=torch.cuda.max_memory_allocated()/2**20)


def calibrate(net,x,l,requested=None):
    if len(x)<2*SPAN+2:
        raise ValueError("calibration needs two real chunks")
    before=[p.detach().clone() for p in net.parameters()]
    for size in ([requested] if requested else [BATCH,BATCH//2,BATCH//4]):
        if size<=0 or BATCH%size:
            raise ValueError(size)
        try:
            engine,cfg=configure_size(net,x,l,size)
            for param,snapshot in zip(net.parameters(),before,strict=True):
                if not torch.equal(param,snapshot):
                    raise RuntimeError("calibration modified model weights")
            net.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            return engine,cfg
        except torch.cuda.OutOfMemoryError:
            log("MEMORY_RETRY",micro=size,logical_batch=BATCH)
        net.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    raise RuntimeError("insufficient memory even with gradient accumulation")


class Runtime:
    def __init__(self,runners,micro):
        self.runners=runners
        self.micro=micro

    def step(self,q,states,fit):
        r=self.runners[fit,states is None]
        size=self.micro
        batch=len(q.remaining)
        if batch==size:
            b,s=(None,None) if states is None else states
            term,b,s=r(q,b,s)
            return term,(b,s)
        if batch%size:
            raise ValueError("wrong virtual batch")
        totals=[]
        updated=[]
        grads=None
        for j,i in enumerate(range(0,batch,size)):
            b,s=(None,None) if states is None else states[j]
            stats,b,s=r(split(q,i,size),b,s)
            totals.append(stats.clone())
            updated.append((clone_group(b),clone_group(s)))
            if fit:
                if grads is None:
                    grads=[p.grad.detach().clone() for p in r.params]
                else:
                    torch._foreach_add_(grads,[p.grad for p in r.params])
        if fit:
            torch._foreach_mul_(grads,size/batch)
            for p,v in zip(r.params,grads,strict=True):
                p.grad=v
        return (torch.stack(totals).sum(0) if fit else torch.cat(totals)),updated
