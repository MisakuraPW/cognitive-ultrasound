"""Paired training attribution. Deployment uses an unmodified field_model.Engine."""
import json
import sys
from pathlib import Path

import torch

from .field_data import log, sha
from .field_mechanism import write_json
from .field_model import masked
from .field_steps import FIT, VAL
from .field_train import main, EPOCHS

WARM = 3
PROBE = ("queries", "direct", "other", "lag_self", "lag_other", "gain", "chosen_gain",
         "best_gain", "pair_accuracy", "score_var", "gain_var", "covariance", "ties", "saturation")


def alternatives(mask, draw):
    # A uniform deletion and three distinct additions. Column 0 of ids restores the action.
    drop = draw.masked_fill(~mask, -torch.inf).argmax(1, keepdim=True)
    ids = torch.cat((drop, draw.masked_fill(mask, -torch.inf).topk(3, 1).indices), 1)
    base = mask.scatter(1, drop, False)
    choices = base[:, None].expand(-1, 4, -1).scatter(2, ids[..., None], True)
    return ids, torch.cat((base[:, None], choices), 1)


@torch.no_grad()
def benefits(net, q, t, old, reader, masks, ids):
    # No CFM trajectory or target is passed into receive. Candidate states are discarded.
    b, k, w = masks.shape

    def repeat(x):
        return x.repeat_interleave(k, dim=0)

    def clone_state(s):
        return type(s)(*(repeat(x) for x in s))

    truth = repeat(q.x[t+1])
    lines = masks.flatten(0, 1)
    _, state, late, _, _ = net.receive(masked(truth, lines), lines,
        clone_state(old), clone_state(reader), repeat(q.noise[t, :, :-1]),
        repeat(q.picks[t, :, :-1]), True)

    def split(pred, target):
        err = (pred.float()-target).square().mean(1).view(b, k, w)
        delta = err[:, :1]-err[:, 1:]
        direct = delta.gather(2, ids[..., None]).squeeze(2)
        return direct, delta.sum(2)-direct

    return (*split(state.image, truth), *split(late, repeat(q.x[t])))


def center(x):
    return x-x.mean(1, keepdim=True)


class Stage:
    fit = FIT[:-1]+PROBE+FIT[-1:]
    val = VAL[:-2]+("min_gap", "age16", "age32", "adjacent")+VAL[-2:]

    def __init__(self, arm, parent=None):
        if arm not in ("warm", "risk", "gain") or (arm == "warm") != (parent is None):
            raise ValueError("warm starts from scratch, risk/gain require a shared warm directory")
        self.arm, self.parent = arm, parent

    def protocol(self, variant, seed, index):
        parent = None
        if self.parent:
            parent = json.loads((self.parent/"complete.json").read_text())
            proto = json.loads((self.parent/"protocol.json").read_text())
            if (proto["mode"], proto["seed"], proto["index"], proto["arm"]) != (variant, seed, index, "warm"):
                raise ValueError("mismatched warm experiment")
            if sha(self.parent/"latest.pt") != parent["checkpoint"]:
                raise ValueError("warm checkpoint changed")
            self.signature = parent["signature"]
        return dict(arm=self.arm, shared=parent, warm_epochs=WARM,
                    epochs=WARM if not self.parent else EPOCHS, patience=None, delta=None,
                    min_epochs=WARM if not self.parent else EPOCHS,
                    selection="warm final for transfer only; branches max mean dual validation dB epochs 4-24",
                    probe="train only, one random lag-eligible frame per case/block, restore + 3 swaps vs common 13",
                    gain_target="20 x within-set centered sum of column MSE decreases averaged over deadlines")

    def check(self, cp):
        if (cp["signature"] != self.signature or cp["epoch"] != WARM+1 or cp["start"]
                or not cp["validated"] or len(cp["curve"]) != WARM):
            raise ValueError("invalid shared checkpoint")

    def release(self, out, sig, curve):
        record = dict(signature=sig, checkpoint=sha(out/"latest.pt"), epoch=curve[-1]["epoch"],
                      updates=curve[-1]["updates"], revision=(out/"revision.txt").read_text().strip())
        write_json(out/"complete.json", record)
        log("SHARED_READY", **record)

    def choose(self, curve):
        if self.arm == "warm" or len(curve) <= WARM:
            return curve[-1], 0, self.arm == "warm" and len(curve) == WARM
        return max(curve[WARM:], key=lambda r:r["selection"]), 0, len(curve) >= EPOCHS

    def decide(self, old, draw):
        if self.arm == "gain":
            score = self.net.policy(old, raw=True)
            ix = score.clamp(-4.,4.).topk(self.net.spec.lines, 1, sorted=False).indices
            return torch.zeros_like(score, dtype=torch.bool).scatter_(1, ix, True), score
        if self.arm != "warm":
            return self.net.policy.choose(old)
        score = self.net.policy(old)
        ix = draw.topk(self.net.spec.lines, 1).indices
        return torch.zeros_like(score, dtype=torch.bool).scatter_(1, ix, True), score

    @staticmethod
    def geometry(mask, belief):
        ix = mask.float().topk(14, 1).indices.sort(1).values
        gap = ix.diff(dim=1)
        return torch.stack((gap.amin(1).float(), (belief.age >= 16).float().mean(1),
                            (belief.age >= 32).float().mean(1), (gap == 1).float().sum(1)), 1)

    def training(self, values):
        # Keep a zero at the original loss index for the sparse gain supervision.
        value = values[:, 7:8] if self.arm != "gain" else values.new_zeros(len(values), 1)
        probe = values.new_zeros(len(values), len(PROBE))
        return torch.cat((values[:, :7], value, probe, values[:, -1:]), 1)

    def probe(self, metrics, q, records):
        steps, b, w = len(q.x)-2, len(q.remaining), self.net.spec.width
        offset = steps-len(records)
        count = (q.remaining-offset).clamp(0,len(records))
        draw = q.exploration[0, :, w:]
        slot = (draw[:, 0]*count).long().clamp_max(len(records)-1)
        row = torch.arange(b, device=slot.device)
        flat = slot*b+row

        def pick(seq):
            return torch.stack(seq).flatten(0,1).index_select(0, flat)

        def state(i):
            return type(records[0][i])(*(pick(list(v)) for v in zip(*(r[i] for r in records))))

        old, reader = state(0), state(1)
        mask, score = (pick([r[i] for r in records]) for i in (2,3))
        ids, masks = alternatives(mask, draw[:, 1:])
        t = slot+offset
        # Build a compact, aligned view with the sampled frame at index 1.
        view = q._replace(x=torch.stack((q.x[t,row], q.x[t+1,row])),
                          noise=q.noise[t,row][None], picks=q.picks[t,row][None])
        parts = benefits(self.net, view, 0, old, reader, masks, ids)
        gain = sum(parts)*.5
        raw = score.gather(1, ids)
        target = center(gain)
        loss = metrics[7]
        if self.arm == "gain":
            # Centering removes a shared context effect. Anchor the intercept
            # to avoid drift into the deployment clamp. No clamp on gradients.
            error = (center(raw)-20*target).square().mean(1)+.1*raw.mean(1).square()
            loss = .5*(error*count).sum()
        a = center(raw.detach().clamp(-4.,4.))
        diff = (a[:, :, None]-a[:, None, :])*(target[:, :, None]-target[:, None, :])
        accuracy = .5+diff.sign().sum((1, 2))/24
        ties = ((diff == 0).float().sum((1, 2))-4)/12
        probe = torch.stack((torch.ones_like(accuracy), *(p.mean(1) for p in parts),
            gain.mean(1), gain[:, 0], gain.amax(1), accuracy, a.square().mean(1),
            target.square().mean(1), (a*target).mean(1), ties,
            (score.detach().abs()>=4).float().mean(1)), 1)
        return torch.cat((metrics[:7], loss[None], (probe*(count>0)[:,None]).sum(0), metrics[-1:]))

    def summarize(self, rec, summary):
        n = summary[8]
        rec["arm"] = self.arm
        for i, key in enumerate(PROBE, 8):
            rec["train_"+key] = int(n) if i == 8 else summary[i]/max(n, 1)
        rec["gain_per_score"] = rec["train_covariance"]/max(1.e-12, rec["train_score_var"])


if __name__ == "__main__":
    out, data, variant, seed, arm, *parent = sys.argv[1:]
    with torch.cuda.stream(torch.cuda.Stream(device="cuda:0")):
        main(Path(out), Path(data), variant, int(seed), Stage(arm, Path(parent[0]) if parent else None))
