"""Training-only credit from conditional one-line interventions. Only one cine
per accelerator step, with no mixture of patients or budget protocols."""
import torch
from .beat import BeatBudget, acquire_beats
from torch.nn import functional as F
from .cycle import (acquire, measured, high_band, mixed_precision,
                    quality_loss, replay)


def evaluate_trace(net, reader, y, mask, ctr, seed, *, legacy=True, conditions=True):
    obs = measured(y,mask)
    if not conditions and not legacy:
        from .physics import maps
        sens,ctx,old = maps(obs.mean(0),ctr),None,None
    else:
        sens,ctx,old = replay(net,obs,mask,ctr,seed,legacy=legacy,conditions=conditions)
    if reader is None:
        return old,None,None
    with mixed_precision(obs):
        image,fit = reader(obs,mask,sens,ctx)
    return old,image,fit


def arms_for(event, seed):
    """Greedy arm and two uniformly sampled legal exchanges for the same slot.
    Bands are stratified only for generating counterfactual training labels.
    They impose no quota, penalty, prior or template at deployment.
    """
    chosen,known = event.chosen,event.known
    if len(chosen)!=1:
        raise ValueError('intervention expects one slice')
    w = chosen.size(-1)
    gen = torch.Generator(device=chosen.device).manual_seed(seed)
    draw = torch.rand(3,1,w,generator=gen,device=chosen.device)
    drop = draw[0].masked_fill(~(chosen & ~known),-1).argmax(-1,keepdim=True)
    common = chosen.scatter(1,drop,False)
    high = high_band(w,chosen.device)
    arms = [chosen]
    for i,band in enumerate((~high,high),1):
        ok = band & ~chosen
        if not ok.any():
            raise ValueError('both bands must have a legal replacement')
        j = draw[i].masked_fill(~ok,-1).argmax(-1,keepdim=True)
        arms.append(common.scatter(1,j,True))
    return torch.stack(arms,1)


def set_logits(event, net, meta, ctr, budget, arms):
    with mixed_precision(event.visible):
        u,pair = event.scores(net,ctr,meta,budget)
    a = arms.float()
    return ((u[:,None]+.5*(a@pair))*a).sum(-1)


def credit_step(net, reader, y, truth, meta, budget, seed, rounds, source, probe):
    """Identical proposals and noise for immediate and cycle credit variants.
    Decisions after the intervention are recomputed, never imposed. For blocked
    schedules scores for other phases of the *same* sweep are unaffected.
    """
    if source not in ('now','cycle'):
        raise ValueError(source)
    ctr = budget.center(1,y.device)
    with torch.no_grad():
        beat = isinstance(budget,BeatBudget)
        if beat and (source!='cycle' or rounds!=budget.beats):
            raise ValueError('beat credit requires matching full-cycle endpoints')
        ref = (acquire_beats(net,y,meta,budget,seed,probe) if beat else
               acquire(net,y,meta,budget,seed,rounds,probe))
        arms = arms_for(ref.probe,seed+19)
        risks = []
        for i,choice in enumerate(arms.unbind(1)):
            if i==0:
                trace = ref
            elif beat:
                trace = acquire_beats(net,y,meta,budget,seed,probe,choice,ref)
            else:
                trace = acquire(net,y,meta,budget,seed,rounds,probe,choice)
            old,x,_ = evaluate_trace(net,reader if source=='cycle' else None,
                                     y,trace.mask,ctr,seed,legacy=source=='now',
                                     conditions=source=='cycle')
            # In both arms the same full-cine loss, same hard decisions and
            # downstream rollout. Only the readout supplying the credit differs.
            risks.append(quality_loss(x if source=='cycle' else old[0],truth))
        cost = torch.stack(risks,dim=1)
        scale = cost.mean(1,keepdim=True).clamp_min(1e-7)
        target = (-35*len(y)*(cost-cost[:,:1])/scale).softmax(1)
    logits = set_logits(ref.probe,net,meta,ctr,budget,arms)
    loss = -(target*F.log_softmax(logits,dim=1)).sum(1).mean()
    return loss,cost.detach()


@torch.no_grad()
def local_value(net,reader,y,truth,mask,ctr,seed,i):
    """Diagnostic only. Exchange ONE line in the sealed mask of phase i, keeping
    all other phases fixed. This is different from the policy training estimand."""
    from .cycle import Decision
    event = Decision(i,-1,None,None,ctr,mask[i])
    arms = arms_for(event,seed+19+i)
    costs = []
    for option in arms.unbind(1)[1:]:
        alt = mask.clone()
        alt[i] = option
        old,x,_ = evaluate_trace(net,reader,y,alt,ctr,seed)
        costs.append(torch.stack([quality_loss(old[0],truth),quality_loss(x,truth)]))
    # Positive => the high-frequency replacement reduced the loss.
    return (costs[0]-costs[1]).flatten().tolist()
