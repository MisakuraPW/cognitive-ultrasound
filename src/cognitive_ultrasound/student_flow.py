"""Three recurrent, conditional velocity fields on one physical polar chart."""

import itertools
import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from .fast_belief.model import Residual
from .sequence_belief import choose

SPECS = {
    "a-small": ("grid", 48, 2),
    "a-large": ("grid", 80, 3),
    "b-small": ("lines", 160, 5),
    "b-large": ("lines", 256, 8),
    "c-small": ("memory", 128, 5),
    "c-large": ("memory", 256, 7),
}
LAYOUTS = {"grid": (28, 28), "lines": (1, 112), "memory": (4, 8)}
CHART = (56, 112)
PARTICLES = 4


@contextmanager
def fp32_attention(enabled):
    """Use one explicit attention kernel policy during both training and evaluation."""
    if not enabled:
        yield
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel

    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)


def depth_chart(image):
    """Average adjacent physical depth rows. Keep every steering angle."""
    return image.reshape(*image.shape[:-2], 56, 2, 112).mean(-2)


def to_tokens(chart, layout):
    rows, cols = layout
    y, x = CHART[0] // rows, CHART[1] // cols
    prefix = chart.shape[:-2]
    return (
        chart.reshape(*prefix, rows, y, cols, x)
        .transpose(-3, -2)
        .reshape(*prefix, rows * cols, y * x)
    )


def to_chart(tokens, layout):
    rows, cols = layout
    y, x = CHART[0] // rows, CHART[1] // cols
    prefix = tokens.shape[:-2]
    return (
        tokens.reshape(*prefix, rows, cols, y, x)
        .transpose(-3, -2)
        .reshape(*prefix, *CHART)
    )


def match_set(source, pair):
    """Unordered balanced 4-to-2 assignment in shared physical coordinates."""
    choices = torch.tensor(
        [
            [0 if i in subset else 1 for i in range(4)]
            for subset in itertools.combinations(range(4), 2)
        ],
        device=source.device,
    )
    distance = (source[:, :, None] - pair[:, None]).square().mean((-1, -2))
    assignment = F.one_hot(choices, num_classes=2).to(distance.dtype)
    cost = torch.einsum("bkj,ckj->bc", distance, assignment)
    chosen = choices[cost.argmin(-1)]
    return pair[torch.arange(len(pair), device=pair.device)[:, None], chosen]


def latent_alignment_loss(model, history, y, mask, pair, teacher_scores, clock, noise):
    """Ordinary straight-line CFM plus unordered endpoint and pre-greedy score supervision."""
    context = model.context(y, mask, history)
    source = history + 0.08 * noise
    teacher = to_tokens(depth_chart(pair), model.layout)
    goal = match_set(source.detach(), teacher)
    tau = clock[:, None, None, None]
    mixed = torch.lerp(source, goal, tau)
    velocity = model.field(mixed, clock, context)
    flow = F.mse_loss(velocity, goal - source)
    endpoint = mixed + (1 - tau) * velocity
    chart = to_chart(endpoint, model.layout)
    target = depth_chart(pair)
    spread = (chart.var(1, unbiased=False) + 1e-8).sqrt()
    target_spread = (target.var(1, unbiased=False) + 1e-8).sqrt()
    spread_loss = F.smooth_l1_loss(spread, target_spread)
    endpoint_loss = F.l1_loss(chart.mean(1), target.mean(1))
    scores = model.scores(endpoint)
    target_distribution = teacher_scores.clamp_min(0) + 1e-5
    target_distribution = target_distribution / target_distribution.sum(
        -1, keepdim=True
    )
    predicted = scores + 1e-5
    predicted = predicted / predicted.sum(-1, keepdim=True)
    scorer = F.kl_div(predicted.log(), target_distribution, reduction="batchmean")
    return flow + 0.5 * endpoint_loss + 0.25 * spread_loss + 0.5 * scorer, (
        flow,
        endpoint_loss,
        spread_loss,
        scorer,
    )


def encoder(width, layers):
    return nn.TransformerEncoder(
        nn.TransformerEncoderLayer(
            width,
            8,
            4 * width,
            dropout=0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        ),
        layers,
        enable_nested_tensor=False,
    )


class GridField(nn.Module):
    def __init__(self, width, layers):
        super().__init__()
        stages = [width, width * 2, width * 3]
        self.input = nn.Conv2d(8 * 2 + 12 + 1, width, 3, padding=1)
        self.high = nn.Sequential(*(Residual(width, width) for _ in range(layers)))
        self.down = nn.Conv2d(width, stages[1], 4, 2, 1)
        self.middle = nn.Sequential(
            *(Residual(stages[1], stages[1]) for _ in range(layers))
        )
        self.deep = nn.Sequential(
            nn.Conv2d(stages[1], stages[2], 4, 2, 1),
            *(Residual(stages[2], stages[2]) for _ in range(layers)),
            nn.Conv2d(stages[2], stages[1], 1),
        )
        self.up = nn.Conv2d(stages[1], width, 1)
        self.output = nn.Sequential(Residual(width, width), nn.Conv2d(width, 8, 1))

    def forward(self, current, history, measured, clock):
        values = torch.cat((current, history, measured, clock), -1)
        x = values.transpose(1, 2).reshape(len(values), values.shape[-1], 28, 28)
        high = self.high(self.input(x))
        mid = self.middle(self.down(high))
        low = self.deep(mid)
        mid = mid + low.repeat_interleave(2, -2).repeat_interleave(2, -1)
        x = high + self.up(mid).repeat_interleave(2, -2).repeat_interleave(2, -1)
        return self.output(x).flatten(2).transpose(1, 2)


class LineField(nn.Module):
    def __init__(self, width, layers):
        super().__init__()
        self.input = nn.Linear(56 * 3 + 2, width)
        self.angle = nn.Parameter(torch.randn(112, width) * 0.012)
        self.sequence = encoder(width, layers)
        self.output = nn.Linear(width, 56)

    def forward(self, current, history, observation, clock):
        x = self.input(torch.cat((current, history, observation, clock), -1))
        return self.output(self.sequence(x + self.angle))


class MemoryField(nn.Module):
    def __init__(self, width, layers):
        super().__init__()
        self.input = nn.Linear(196 * 2 + 1, width)
        self.measurement = nn.Linear(59, width)
        self.angle = nn.Embedding(112, width)
        self.slots = nn.Parameter(torch.randn(32, width) * 0.012)
        self.observe = nn.MultiheadAttention(width, 8, dropout=0, batch_first=True)
        self.sequence = encoder(width, layers)
        self.output = nn.Linear(width, 196)

    def observation_tokens(self, lines, ids):
        angle = ids.to(lines.dtype).unsqueeze(-1) * (2 * math.pi / 112)
        token = torch.cat((lines, angle.sin(), angle.cos(), torch.ones_like(angle)), -1)
        return self.measurement(token) + self.angle(ids)

    def forward(self, current, history, observed, clock):
        x = self.input(torch.cat((current, history, clock), -1)) + self.slots
        updates, _ = self.observe(x, observed, observed, need_weights=False)
        return self.output(self.sequence(x + updates))


class MemoryQuery(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.keys = nn.Linear(196, width)
        self.slots = nn.Parameter(torch.randn(32, width) * 0.012)
        self.angle = nn.Parameter(torch.randn(112, width) * 0.012)
        self.attention = nn.MultiheadAttention(width, 8, dropout=0, batch_first=True)
        self.features = nn.Linear(width, 16)

    def forward(self, memory):
        keys = self.keys(memory) + self.slots
        queries = self.angle.expand(len(memory), -1, -1)
        update, _ = self.attention(queries, keys, keys, need_weights=False)
        return self.features(update + queries)


class StudentFlow(nn.Module):
    def __init__(self, candidate, *, stable=False):
        super().__init__()
        self.stable = stable
        self.family, width, layers = SPECS[candidate]
        self.layout = LAYOUTS[self.family]
        field = {"grid": GridField, "lines": LineField, "memory": MemoryField}[
            self.family
        ]
        self.velocity = field(width, layers)
        self.score_features = nn.Sequential(
            nn.Linear(56, 32), nn.SiLU(), nn.Linear(32, 16)
        )
        self.query = MemoryQuery(width) if self.family == "memory" else None

    def initialize(self, pair, mask, measurement, eps):
        # Keep both official parents, with two antithetic children conditioned on each parent.
        pair = torch.where(mask[:, None, None], measurement[:, None], pair)
        pair = to_tokens(depth_chart(pair), self.layout)
        perturb = 0.025 * to_tokens(eps, self.layout)
        return torch.stack((pair + perturb, pair - perturb), dim=2).flatten(1, 2)

    def context(self, measurement, mask, history):
        measured = depth_chart(measurement.masked_fill(~mask[:, None], 0))
        if self.family == "grid":
            # Embed the explicit 112-bit mask into the same local four-angle cells.
            packed = to_tokens(measured, self.layout)
            occupied = to_tokens(
                mask[:, None].expand_as(measured).to(measured.dtype), self.layout
            )
            observation = torch.cat((packed, occupied[..., :4]), -1)
        elif self.family == "lines":
            observation = torch.cat(
                (measured.transpose(-1, -2), mask.unsqueeze(-1)), -1
            )
        else:
            ids = torch.argsort(
                mask.to(torch.int8), dim=-1, descending=True, stable=True
            )[:, :14]
            lines = measured.transpose(-1, -2).gather(
                1, ids[..., None].expand(-1, -1, 56)
            )
            observation = self.velocity.observation_tokens(lines, ids)
        return history, observation

    def field(self, state, clock, context):
        history, observation = context
        b, k, n, _ = state.shape
        clock = clock[:, None, None, None].expand(b, k, n, 1).flatten(0, 1)
        observation = observation.repeat_interleave(k, 0)
        velocity = self.velocity(
            state.flatten(0, 1), history.flatten(0, 1), observation, clock
        )
        velocity = velocity.reshape_as(state)
        if self.stable:
            # A bounded learned residual with linear damping keeps repeated Euler
            # updates from amplifying an unconstrained state-to-state projection.
            velocity = 2 * torch.tanh(velocity / 2) - 0.5 * state
        return velocity

    def advance(self, history, measurement, mask, eps, steps):
        context = self.context(measurement, mask, history)
        state = history + 0.08 * eps
        for i in range(steps):
            clock = state.new_full((len(state),), i / steps)
            state = state + self.field(state, clock, context) / steps
        return state

    def scores(self, state):
        chart = to_chart(state, self.layout)
        x = self.score_features(chart.transpose(-1, -2))
        if self.query is not None:
            x = x + self.query(state.flatten(0, 1)).unflatten(0, state.shape[:2])
        feature_spread = x.var(1, unbiased=False).mean(-1)
        physical_spread = chart.var(1, unbiased=False).mean(-2)
        return feature_spread + physical_spread

    def action(self, state):
        return choose(self.scores(state))

    def counts(self):
        velocity = sum(p.numel() for p in self.velocity.parameters())
        auxiliary = sum(p.numel() for p in self.score_features.parameters())
        if self.query is not None:
            auxiliary += sum(p.numel() for p in self.query.parameters())
        return dict(
            velocity=velocity, score_readout=auxiliary, total=velocity + auxiliary
        )
