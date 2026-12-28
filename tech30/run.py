"""Six whole-subject folds per arm, followed by locked, paired comparisons."""
import itertools
import json
import os
from pathlib import Path
import sys

import torch
import numpy as np

from cognitive_ultrasound.field_mechanism import write_json, write_rows
from meas27.training import grouped, partition, run_sequence, measures
from meas27.transfer import mainfold, digest
from meas28.experiment import audit
from meas28.mrbench import setup, read
from .native import Native
from .pack import Bank, GROUPS, BUDGETS, W

ARMS = [f'{k}-{feature}-{plan}' for k, feature, plan in
        itertools.product(BUDGETS, ('env', 'iq'), ('score', 'set'))]


class RegularTest:
    """Independent post-lock control only. The first exposure stays identical."""
    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def configure(self, width):
        self.model.configure(width)
        self.t = 0

    def choose(self, previous, rand, control):
        t = self.t
        self.t += 1
        if previous is None:
            return self.model.choose(previous, rand)
        k = self.model.spec.lines
        idx = ((torch.arange(k, device=rand.device) * W) // k + t-1) % W
        return torch.zeros_like(rand, dtype=torch.bool).index_fill_(1, idx, True), None


@torch.no_grad()
def regular_test(model, src, rows, dev, folder):
    """Re-use exactly the frozen weights. No regular mask in training or selection."""
    checkpoint = folder / 'best.pt'
    if digest(checkpoint) != read(folder / 'locked.json')['sha']:
        raise ValueError('invalid frozen model')
    model.load_state_dict(torch.load(checkpoint, map_location=dev, weights_only=True)['model'])
    net = RegularTest(model.eval())
    results = []
    for i, row in enumerate(rows):
        x, y, _ = src.batch([row], dev)
        a, b, ref, m, _ = run_sequence(net, x, 810000+i)
        r = dict(key=row['key'], group=row['group'], arm='regular', frames=row['frames'])
        for mode, output in [('now', a), ('lag', b), ('raw', ref)]:
            r.update({mode+'_'+k: v for k, v in measures(output[:, 0], y[:, 0]).items()})
            err = (output.clamp(0., 1.) - y).abs()
            if (err*m[:, :, None]).max() > 1.e-6:
                raise ValueError('data consistency')
            r[mode+'_unmeasured_mae'] = float((err*~m[:, :, None]).mean() / (1-row['lines']/W))
        results.append(r)
    return results


def by_subject(rows):
    fields = [k for k in rows[0] if k not in ('key', 'group', 'arm', 'frames', 'width', 'lines')]
    stats = grouped(rows, fields)
    subjects = []
    for g in GROUPS:
        part = [r for r in rows if r['group'] == g]
        if not part:
            raise ValueError('empty fold')
        subjects.append(dict(group=g, clips=len(part), frames=sum(int(r['frames']) for r in part),
                             **grouped(part, fields)))
    if 'now_wall_s' in rows[0]:
        for mode in ('now', 'lag'):
            stats[mode+'_whole_fps'] = sum(r['frames'] for r in rows) / sum(r[mode+'_wall_s'] for r in rows)
    return stats, subjects


def train(task, out):
    if task not in ARMS:
        raise ValueError(task)
    dev = setup()
    rev = os.environ['M27_REV']
    lines, features, policy = task.split('-')
    k = int(lines)
    src = Bank(out.parent / 'pack', k, dev)
    print('READY', task, len(src.rows), 'clips', torch.cuda.get_device_name(), flush=True)
    observed, regular, costs = [], [], []
    for g in GROUPS:
        parts = partition(src.rows, g)
        details = dict(task=task, split=g, budget=k, measurement=features, plan=policy,
                       input='official Technion beamformed lines, 60 dB', readout='predictive Dual',
                       particles=4, nfe_cold=4, nfe_warm=2, causal_calibration=18,
                       lag='one frame; immediate fallback for first and last', from_scratch=True)
        def factory():
            return Native(k, features, policy)
        spec = dict(data=parts, factory=factory, details=details)
        folder = out / g
        torch.cuda.reset_peak_memory_stats()
        if not (folder / 'result.json').exists():
            mainfold(src, src.rows, g, folder, dev, setup=spec)
        if read(folder / 'protocol.json')['extension'] != details:
            raise ValueError('wrong model')
        summary = read(folder / 'result.json')
        if summary['revision'] != rev:
            raise ValueError('cross-revision fold')
        costs.append({key: summary[key] for key in ('arm', 'steps', 'train_s', 'val_s', 'test_s',
                                                    'peak_gib', 'locked')})
        observed.extend(audit(folder, parts['test'], 'tech'))
        regular.extend(regular_test(factory().to(dev), src, parts['test'], dev, folder))
    stats, means = {}, {}
    for tag in ('active', 'random', 'regular'):
        rows = regular if tag == 'regular' else [v for v in observed if v['arm'] == tag]
        if (sorted(v['key'] for v in rows) != sorted(v['key'] for v in src.rows)
                or sum(v['frames'] for v in rows) != 777):
            raise ValueError('missing held-out cases')
        write_rows(out / (tag+'.csv'), rows)
        stats[tag], means[tag] = by_subject(rows)
        write_rows(out / (tag+'_subjects.csv'), means[tag])
    rec = dict(task=task, revision=rev, job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(),
               groups=6, clips=25, frames=777, lines=k, acceleration=W/k, results=stats,
               subject=means, costs=costs)
    print('AUDIT', task, stats, flush=True)
    write_json(out / 'ok.json', rec)


def paired(a, b, label):
    rows = []
    for metric in ('now_psnr', 'lag_psnr', 'now_ssim', 'lag_ssim',
                   'now_unmeasured_mae', 'lag_unmeasured_mae'):
        if [v['group'] for v in a] != list(GROUPS) or [v['group'] for v in b] != list(GROUPS):
            raise ValueError('inconsistent subjects')
        delta = np.array([x[metric] - y[metric] for x, y in zip(a, b)])
        direction = -1 if 'mae' in metric else 1
        rows.append(dict(comparison=label, metric=metric, mean_difference=float(delta.mean()),
                         better_subjects=int((delta*direction > 0).sum()), **dict(zip(GROUPS, delta.tolist()))))
    return rows


def report(out):
    results = {task: read(out.parent / task / 'ok.json') for task in ARMS}
    summary, differences = [], []
    for task, rec in results.items():
        if (rec['revision'] != os.environ['M27_REV'] or rec['task'] != task or rec['frames'] != 777
                or rec['groups'] != 6 or rec['clips'] != 25):
            raise ValueError('incomplete or mixed protocol')
        summary.append(dict(arm=task, job=rec['job'], gpu=rec['gpu'], lines=rec['lines'],
                            **rec['results']['active']))
        for tag in ('random', 'regular'):
            differences.extend(paired(rec['subject']['active'], rec['subject'][tag], task+' minus '+tag))
        k, f, p = task.split('-')
        for check, base in ((f == 'iq', f'{k}-env-{p}'), (p == 'set', f'{k}-{f}-score')):
            if check:
                differences.extend(paired(rec['subject']['active'], results[base]['subject']['active'],
                                          task+' minus '+base))
    write_rows(out / 'summary.csv', summary)
    write_rows(out / 'paired.csv', differences)
    write_json(out / 'ok.json', dict(revision=os.environ['M27_REV'], arms=ARMS,
                inference='clip mean within subject, equal across six subjects',
                compare_timing=len({r['gpu'] for r in summary}) == 1))


if __name__ == '__main__':
    task, out = sys.argv[1], Path(sys.argv[2])
    if task == 'report':
        report(out)
    else:
        train(task, out)
