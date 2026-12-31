"""Search transfer and a sibling-relative combat objective from self-play only."""

from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np
import torch

from g26_eval import HEROES
from g26_model import batch
from g56_policy import offset
from g92_policy import Practice, losses
from g106_train import REPLAY, extract, manifest
from g117_replay import N, gather
from v8_collect import digest
from v9_data import decode


def relative(scores):
    """Subtract the mean of the other trials. Do not inflate tiny differences."""
    y = np.asarray(scores, float)
    if y.shape != (N,) or not np.isfinite(y).all() or y.min() < 0 or y.max() > 1:
        raise ValueError("invalid sibling estimates")
    return (y - y.mean()) * N / (N - 1)


def decode_trial(trial):
    src = Path(trial["file"])
    if trial["cap"] or digest(src) != trial["data"]:
        raise ValueError("incomplete combat sample")
    remaining = dict(trial["offsets"])
    if len(remaining) != len(trial["offsets"]):
        raise ValueError("duplicate probe")
    for r in decode(src):
        if not remaining:
            break
        if not r["is_combat"] or r["n_classes"] <= 1:
            continue
        d = offset(remaining.pop(r["index"]))
        if d.shape != (r["n_classes"],) or not np.isfinite(r["logits"]).all():
            raise ValueError("bad search scores")
        # Detach views from the much larger trace of the remaining run.
        yield (
            {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in r.items()},
            d,
        )
    if remaining:
        raise ValueError("missing action")


def late():
    out = {h: [] for h in HEROES}
    for state, data in gather("train", ("standard",), 0):
        trials = data["standard"]
        a = relative([0.70 * t["clear"] + 0.30 * t["joy"] for t in trials])
        for trial, adv in zip(trials, a, strict=True):
            for r, d in decode_trial(trial):
                out[state["hero"]].append((r, d, float(adv)))
    return list(out.values())


def tensors(rows):
    b, e, z, m = batch([v for v, _, _ in rows])
    bonus = torch.zeros_like(z)
    for j, (_, d, _) in enumerate(rows):
        bonus[j, : len(d)] = torch.from_numpy(d)
    actions = torch.tensor([v["a"] for v, _, _ in rows])
    advantage = torch.tensor([a for _, _, a in rows], dtype=z.dtype)
    if e.any() or not b.is_combat.all() or not m.gather(1, actions[:, None]).all():
        raise ValueError("unexpected combat batch")
    return b, e, z, m, bonus, actions, advantage


@torch.no_grad()
def verify(net, pool):
    high = 0
    for group in pool:
        for start in range(0, len(group), 64):
            b, e, z, m, d, _, _ = tensors(group[start : start + 64])
            err = (net(b, e) + d - z)[m].abs().max().item()
            if not 0 <= err < 5e-4:
                raise ValueError(("stale action probabilities", err))
            high = max(high, err)
    return high


def clipped(logits, old, mask, index, adv):
    def chosen(x):
        return (
            x.masked_fill(~mask, -1e7)
            .log_softmax(1)
            .gather(1, index[:, None])
            .flatten()
        )

    rho = (chosen(logits) - chosen(old)).exp()
    return -torch.minimum(rho * adv, rho.clamp(0.8, 1.2) * adv).mean(), (
        abs(rho - 1) > 0.2
    ).float().mean()


def pools():
    # Retain Act 1 teacher samples in their original hero-balanced order.
    bank = {h: [] for h in HEROES}
    for sample in manifest(False):
        for v, act, _, _, _ in extract(sample):
            if act == 1:
                bank[sample["hero"]].append(
                    (v, np.zeros(v["n_classes"], np.float32), 0.0)
                )
    first = list(bank.values())
    if len(first) != 2 or any(len(x) < 16 for x in first):
        raise ValueError("expected two hero pools")
    return first + late()


def transfer(self, data, i):
    stats = Practice.learn(self, data, i)
    rng = Random(11721000 + i)
    aux = []
    for _ in range(REPLAY):
        rows = [v for group in self.pool for v in rng.sample(group, 16)]
        b, e, z, m, bonus, actions, adv = tensors(rows)
        self.opt.zero_grad(set_to_none=True)
        raw = self.net(b, e)
        base, card, _ = losses(raw, z, m, b.cls_kind)
        effect, clipping = clipped(
            raw[32:] + bonus[32:], z[32:], m[32:], actions[32:], adv[32:]
        )
        objective = base + card + self.scale * effect
        objective.backward(inputs=self.params)
        torch.nn.utils.clip_grad_norm_(self.params, 0.5, error_if_nonfinite=True)
        self.opt.step()
        aux.append(
            [
                float(x.detach())
                for x in (base, card, effect, clipping, adv[32:].abs().mean())
            ]
        )
    self.net.zero_grad(set_to_none=True)
    stats["matched"] = {
        k: fmean(c)
        for k, c in zip(
            ("search", "conditional", "relative", "clipped", "signal"),
            zip(*aux, strict=True),
            strict=True,
        )
    }
    stats["updates"] = len(aux)
    return stats
