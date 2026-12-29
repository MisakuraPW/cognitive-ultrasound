"""Twelve independent Technion runs with shared locked Echo and optional CAMUS inputs."""
import os
from pathlib import Path
import sys
import time

import torch

from cognitive_ultrasound.field_mechanism import write_json, write_rows
from meas27.training import partition, run_sequence
from meas28.experiment import audit
from meas28.mrbench import read, setup
from tech30.pack import Bank, BUDGETS, GROUPS, sha
from tech30.run import by_subject, paired
from .model import CONFIG, ECHO, weights
from .train import init_model, train_fold, adapt, EPOCHS

TASKS = [f'{k}-{arm}' for k in BUDGETS for arm in CONFIG]
PACK = 'a4d3a3d8aded659bb07ed3be1caa8ffa0449ed7cddf87317538c899fcecbc31d'


def data(out, k, device):
    root = out.parent.parent/'tech30'/'pack'
    if sha(root/'index.json') != PACK:
        raise ValueError('original data index changed')
    return Bank(root, k, device)


@torch.no_grad()
def check(out):
    torch.set_num_threads(2)
    echo = weights(Path(os.environ['T32_WEIGHT']))
    dev = torch.device('cpu')
    bank = data(out, 18, dev)
    # No test labels or quality information used. Verify causality on synthetic inputs.
    torch.manual_seed(811)
    x = torch.rand(3, 1, 1, 652, 140)
    for i, arm in enumerate(CONFIG):
        net = init_model(arm, BUDGETS[i%2], echo).eval()
        a, b, ref, m, _ = run_sequence(net, x, 900)
        q = x.masked_fill(~m[:, :, None, None], float('nan'))
        aa, bb, rr, mm, _ = run_sequence(net, q, 900)
        for v, u in ((aa,a), (bb,b), (rr,ref), (mm,m)):
            if not torch.equal(v, u):
                raise ValueError('unobserved ray access')
        for v in (a,b,ref):
            if float(((v-x[:, :, 0]).abs()*m[:, :, None]).max()) > 1.e-6:
                raise ValueError('measured-ray inconsistency')
        print('TRANSFER OK', arm, net.low.height, net.low.width, net.spec.lines, flush=True)
    write_json(out/'ok.json', dict(revision=os.environ['T32_REV'], source=ECHO, arrays=len(echo),
               parameters=sum(p.numel() for p in echo.values()), series=len(bank.rows), data=PACK))


def train(task, out):
    if task not in TASKS:
        raise ValueError(task)
    rev = os.environ['T32_REV']
    stamp = read(out.parent/'check'/'ok.json')
    if stamp['revision'] != rev or stamp['source'] != ECHO or stamp['data'] != PACK:
        raise ValueError('input lock missing')
    start = time.time()
    dev = setup()
    amp = torch.cuda.is_bf16_supported()
    lines, arm = task.split('-')
    k = int(lines)
    echo = weights(Path(os.environ['T32_WEIGHT']))
    print('START TRANSFER', task, torch.cuda.get_device_name(), 'bf16', amp, flush=True)
    reader = adapt(out, arm, k, echo, dev, rev, amp)
    src = data(out, k, dev)
    rows, details = [], {}
    for g in GROUPS:
        folder = out/g
        if not (folder/'result.json').exists():
            train_fold(arm, k, g, folder, src, echo, reader, dev, rev, amp)
        result = read(folder/'result.json')
        details[g] = result
        p = read(folder/'protocol.json')
        held = partition(src.rows, g)['test']
        if (result['revision'] != rev or p['arm'] != arm or p['test_subject'] != g or p['lines'] != k
                or p['epochs'] != EPOCHS or p['initialization'] != ECHO
                or sha(folder/'best.pt') != result['locked']['sha']):
            raise ValueError('invalid fold lock')
        rows.extend(audit(folder, held, 'tech'))
    scores, means = {}, {}
    for tag in ['active', 'random']:
        records = [r for r in rows if r['arm'] == tag]
        if (sorted(r['key'] for r in records) != sorted(r['key'] for r in src.rows)
                or sum(r['frames'] for r in records) != 777):
            raise ValueError('missing held out examples')
        write_rows(out/(tag+'.csv'), records)
        scores[tag], means[tag] = by_subject(records)
        write_rows(out/(tag+'_subjects.csv'), means[tag])
    print('SUMMARY', task, scores['active'], flush=True)
    write_json(out/'ok.json', dict(revision=rev, job=os.environ['SLURM_JOB_ID'], task=task, lines=k,
               data=PACK, echo=ECHO, clips=25, frames=777, gpu=torch.cuda.get_device_name(),
               gpu_partition=os.environ['SLURM_JOB_PARTITION'], total_s=time.time()-start,
               peak_gib=torch.cuda.max_memory_allocated()/2**30, results=scores, subject=means, folds=details))


def report(out):
    rev = os.environ['T32_REV']
    summary, delta = [], []
    results = {t:read(out.parent/t/'ok.json') for t in TASKS}
    for task, rec in results.items():
        if (rec['revision'] != rev or rec['data'] != PACK or rec['echo'] != ECHO or rec['task'] != task
                or rec['frames'] != 777 or rec['clips'] != 25 or set(rec['folds']) != set(GROUPS)):
            raise ValueError(task)
        s = rec['results']['active']
        summary.append(dict(task=task, job=rec['job'], gpu=rec['gpu'], partition=rec['gpu_partition'],
                            frames=rec['frames'], gain_vs_interp=s['now_psnr']-s['raw_psnr'],
                            lag_gain=s['lag_psnr']-s['now_psnr'], **s))
    for k in BUDGETS:
        for a,b in [('B','A'),('C','A'),('B','C'),('D','C'),('E','D'),('F','C'),('E','F')]:
            x,y = f'{k}-{a}', f'{k}-{b}'
            delta.extend(paired(results[x]['subject']['active'], results[y]['subject']['active'],
                                f'{x} minus {y}'))
    write_rows(out/'summary.csv', summary)
    write_rows(out/'paired.csv', delta)
    write_json(out/'ok.json', dict(revision=rev, arms=TASKS, participants=6, clips=25, frames=777,
               aggregation='clip average within subject, equal subject weights',
               compare_timing=False, metric='quality only'))
    print('PAIRED OK', len(summary), len(delta))


if __name__ == '__main__':
    name, folder = sys.argv[1], Path(sys.argv[2])
    if name == 'report':
        report(folder)
    elif name == 'check':
        check(folder)
    else:
        train(name, folder)
