"""Transfer with independent subject folds. All reader learning stays on the native grid."""
import math
import time
from pathlib import Path

import numpy as np
import torch

from cognitive_ultrasound.field_mechanism import write_json, write_rows
from meas27.adapter import selected
from meas27.training import SEED, SPAN, BATCH, partition, batches, validation
from meas27.transfer import save, finish
from tech30.pack import sha
from .model import Adapted, initialize, ECHO, CONFIG
from .camus import Camus

EPOCHS = 48
WARM = 4
CAMUS_EPOCHS = 4
LR = dict(flow=6e-5, policy=4e-5, reader=1.5e-4, residual=5e-4)


def optimizer(net):
    groups = []
    for name, lr in LR.items():
        ps = [p for key, p in net.named_parameters()
              if ('residual' if key.startswith('reader.residual.') else key.split('.')[0]) == name]
        if ps:
            groups.append(dict(params=ps, lr=lr, peak=lr, name=name))
    if sum(len(g['params']) for g in groups) != len(list(net.parameters())):
        raise ValueError('unregistered trainable weights')
    return torch.optim.AdamW(groups, betas=(.9, .99), weight_decay=1e-4, fused=next(net.parameters()).is_cuda)


def freeze_acquisition(net, freeze):
    net.flow.requires_grad_(not freeze)
    net.policy.requires_grad_(not freeze)


def exchange(net, records, raw, truth, lens, seed):
    # One random eligible time per sequence/block, independently drawn for each video.
    first = records[0][0]
    count = (lens-first).clamp(0, len(records))
    dev, b = truth.device, len(lens)
    draw = torch.rand(b, generator=torch.Generator(device=dev).manual_seed(seed), device=dev)
    pos = (draw*count).long().clamp_max(len(records)-1)
    row = torch.arange(b, device=dev)
    t = first+pos

    def take(values):
        return torch.stack(values)[pos, row]

    def at(j):
        return take([r[j] for r in records])

    def state(j):
        return type(records[0][j])(*(take(v) for v in zip(*(r[j] for r in records))))

    ids, target = net.gain(raw[t, row], truth[t, row], truth[t-1, row], at(1), state(3), state(4),
                           at(5), at(6), at(7))
    scores = at(2).gather(1, ids)
    avg = scores.mean(1, keepdim=True)
    return .5*count*((scores-avg-target).square().mean(1)+.1*avg[:, 0].square())


def train_batch(net, opt, raw, y, lens, e, epochs, ib, nb, step, amp, reader_only):
    n, b = y.shape[:2]
    prev = mem = None
    dev = y.device
    totals = y.new_zeros(7)
    labels = None if reader_only else net.supervision(y.flatten(0, 1)).unflatten(0, (n, b))
    seed = SEED+100000*e+200*ib
    for start in range(0, n, SPAN):
        opt.zero_grad(set_to_none=True)
        count = min(n-start, SPAN)
        records = []
        loss = 0.
        with torch.autocast(device_type=dev.type, enabled=amp, dtype=torch.bfloat16):
            for t in range(start, start+count):
                live = (lens > t).float()
                nxt = (lens > t+1).float()
                eps, idx, clock, rand, draw = net.noise(b, seed+t, not reader_only)
                mask, score = net.choose(prev, rand)
                if t >= 2 and not reader_only:
                    records.append((t, mask, score, prev.truncated(), mem.stopped(), eps, idx, draw))
                target = None if reader_only else torch.stack([labels[t], labels[min(t+1, n-1)]], 1)
                obs = selected(raw[t], mask)
                prev, mem, late, pred, _, (ctx, fm_mask) = net.receive(
                    obs, mask, prev, mem, eps, idx, t >= 2, target, clock, nxt)
                if reader_only:
                    fm = live*0
                else:
                    costs = net.flow.losses(prev, ctx, fm_mask, target, nxt, warm=t > 0)
                    fm = costs[:, 0]+costs[:, 1]+.1*(costs[:, 2]+costs[:, 3])

                def mse(a, v):
                    return 4.*(a-v).square().mean((1, 2))

                now = mse(mem.image, y[t])*net.spec.correction
                lag = mse(late, y[t-1])*net.spec.correction if t >= 2 else live*0
                forecast = mse(pred, y[t]) if t else live*0
                joint = fm+now+lag+.1*forecast
                loss = loss+(joint*live).sum()
                totals += (torch.stack([joint, fm, now, lag, forecast, live*0, live]).detach()*live).sum(1)
            if records:
                head = exchange(net, records, raw, y, lens, 10000000+seed+start).sum()
                totals[5] += head.detach()
                totals[0] += .1*head.detach()
                loss = loss+.1*head
        (loss/(count*b)).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        frac = (e-1+(ib+start/n)/nb)/epochs
        scale = min(1., (step+1)/24)*(.1+.9*.5*(1.+math.cos(math.pi*frac)))
        for pg in opt.param_groups:
            pg['lr'] = pg['peak']*scale
        opt.step()
        step += 1
        prev, mem = prev.truncated(), mem.stopped()
    return totals, step


def training_epoch(net, opt, src, rows, dev, e, epochs, steps, amp, reader_only, adapting=False):
    net.train()
    freeze_acquisition(net, reader_only)
    blocks = batches(rows, e)
    if adapting:
        # Group by clip length to avoid processing large amounts of padding.
        rs = sorted([v for batch in blocks for v in batch], key=lambda r: r['frames'])
        blocks = [rs[i:i+BATCH] for i in range(0, len(rs), BATCH)]
        np.random.default_rng(811+e).shuffle(blocks)
    total = torch.zeros(7, device=dev)
    start = time.time()
    for ib, rs in enumerate(blocks):
        x, y, lens = src.batch(rs, dev)
        stats, steps = train_batch(net, opt, x, y, lens, e, epochs, ib, len(blocks), steps, amp, reader_only)
        total += stats
        if adapting and (ib+1) % 25 == 0:
            print('CAMUS reader', e, ib+1, '/', len(blocks), 'frames', int(total[-1]), flush=True)
    v = total.cpu().numpy()
    if not np.isfinite(v).all() or v[-1] != sum(r['frames'] for r in rows):
        raise ValueError('training frame count or nonfinite loss')
    r = dict(zip(['loss', 'fm', 'now_loss', 'lag_loss', 'pred_loss', 'head'], map(float, v[:-1]/v[-1])))
    return dict(epoch=e, steps=steps, train_s=time.time()-start, frames=int(v[-1]),
                reader_only=reader_only, **r)


def restore(path, net, opt, protocol):
    if not path.exists():
        return []
    ck = torch.load(path, weights_only=True, map_location=next(net.parameters()).device)
    if ck['protocol'] != protocol:
        raise ValueError('incompatible resume')
    net.load_state_dict(ck['model'], strict=True)
    opt.load_state_dict(ck['optimizer'])
    return ck['curve']


def snapshot(path, net, opt, protocol, curve):
    save(path, dict(model=net.state_dict(), optimizer=opt.state_dict(), protocol=protocol, curve=curve))


def init_model(arm, k, echo):
    torch.manual_seed(SEED)
    net = Adapted(arm, k)
    initialize(net, echo)
    return net


def adapt(out, arm, k, echo, dev, revision, amp):
    if not CONFIG[arm][2]:
        return None
    path = out/'camus_reader.pt'
    src = out.parent/'camus'
    protocol = dict(arm=arm, lines=k, echo=ECHO, seed=SEED, epochs=CAMUS_EPOCHS,
                    revision=revision, source=sha(src/'index.json'), frozen=['flow', 'policy'])
    if not path.exists():
        bank = Camus(src, dev)
        model = init_model(arm, k, echo).to(dev)
        opt = optimizer(model)
        curve = restore(out/'adapt_last.pt', model, opt, protocol)
        for e in range(len(curve)+1, CAMUS_EPOCHS+1):
            r = training_epoch(model, opt, bank, bank.rows, dev, e, CAMUS_EPOCHS,
                               curve[-1]['steps'] if curve else 0, amp, True, adapting=True)
            curve.append(r)
            write_rows(out/'camus_curve.csv', curve)
            snapshot(out/'adapt_last.pt', model, opt, protocol, curve)
            print('READER ADAPT', r, flush=True)
        for name, p in model.named_parameters():
            if not name.startswith('reader.') and not torch.equal(p.cpu(), echo[name]):
                raise ValueError('CAMUS modified acquisition')
        save(path, dict(protocol=protocol, reader=model.reader.state_dict(), curve=curve))
        write_json(out/'camus.json', dict(**protocol, sha=sha(path), frames=9964, cases=500,
                   updates=curve[-1]['steps'], acquisition_unchanged=True))
    result = torch.load(path, map_location='cpu', weights_only=True)
    if result['protocol'] != protocol or len(result['curve']) != CAMUS_EPOCHS:
        raise ValueError('wrong reader initialization')
    return result['reader']


def train_fold(arm, k, g, folder, src, echo, adapted, dev, revision, amp):
    data = partition(src.rows, g)
    folder.mkdir(exist_ok=True)
    model = init_model(arm, k, echo)
    if adapted is not None:
        model.reader.load_state_dict(adapted, strict=True)
    model.to(dev)
    opt = optimizer(model)
    details = dict(arm=arm, lines=k, test_subject=g, input_sha=sha(src/'index.json'),
                   split={s:[r['key'] for r in rs] for s, rs in data.items()},
                   frames={s:sum(r['frames'] for r in rs) for s, rs in data.items()},
                   initialization=ECHO, inherited=sum(v.numel() for v in echo.values()),
                   extra=sum(p.numel() for p in model.parameters())-385915,
                   camus=sha(folder.parent/'camus_reader.pt') if adapted is not None else None,
                   belief=[model.low.height, model.low.width], output=[model.height, model.width],
                   fit='bf16' if amp else 'fp32', infer='fp32', seed=SEED, epochs=EPOCHS, batch=BATCH,
                   span=SPAN, lr=LR, frozen_first=WARM, steps=[4, 2], particles=4,
                   selection='max mean of validation now and lag PSNR, ties earlier', revision=revision)
    write_json(folder/'protocol.json', details)
    curve = restore(folder/'last.pt', model, opt, details)
    print('FOLD', g, details['frames'], 'resume', len(curve), flush=True)
    for e in range(len(curve)+1, EPOCHS+1):
        r = training_epoch(model, opt, src, data['train'], dev, e, EPOCHS, curve[-1]['steps'] if curve else 0,
                           amp, e <= WARM)
        start = time.time()
        v = validation(model, src, data['val'], dev)
        score = (v['now']+v['lag'])*.5
        r.update(val_s=time.time()-start, validation=score, **v)
        if not curve or score > max(z['validation'] for z in curve):
            save(folder/'best.pt', dict(model=model.state_dict(), selection=r))
        curve.append(r)
        write_rows(folder/'curve.csv', curve)
        snapshot(folder/'last.pt', model, opt, details, curve)
        print('EPOCH', g, e, 'updates', r['steps'], 'val', round(v['now'],4), round(v['lag'],4),
              's', round(r['train_s']+r['val_s'],2), flush=True)
    chosen = max(curve, key=lambda r:r['validation'])
    best = torch.load(folder/'best.pt', weights_only=True, map_location=dev)
    if best['selection'] != chosen:
        raise ValueError('validation selection mismatch')
    model.load_state_dict(best['model'], strict=True)
    lock = dict(epoch=chosen['epoch'], validation=chosen['validation'], sha=sha(folder/'best.pt'))
    write_json(folder/'locked.json', lock)
    start = time.time()
    result = finish(folder, model, src, data['test'], dev)
    if sha(folder/'best.pt') != lock['sha']:
        raise ValueError('checkpoint changed')
    write_json(folder/'result.json', dict(revision=revision, steps=curve[-1]['steps'], locked=lock,
               test_s=time.time()-start, train_s=sum(r['train_s'] for r in curve),
               val_s=sum(r['val_s'] for r in curve), evaluation=result))
    print('TEST', g, lock, result['active']['now_psnr'], result['active']['lag_psnr'], flush=True)
