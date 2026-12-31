"""Measure interaction between two stages of combat transfer and joint PPO."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch

import g89_collect
import g110_train as base
import g112_train as focus
from g26_eval import HEROES
from g26_model import batch
from g69_policy import policy
from g89_audit import PANEL_FILE, panel
from g91_policy import SHARED
from g92_policy import REPEATS, Practice
from g98_audit import repaired
from g106_train import REPLAY
from g111_rescue import mixed
from g111_train import schedule
from g116_online import Checked
from g116_play import BASE, CELLS, TEST
from v8_collect import digest


def sources(k):
    if k not in CELLS:
        raise ValueError("unknown comparison")
    return focus.sources("local") | {
        str(p): digest(Path(p))
        for p in (
            "GRAPH116_PLAN.md",
            "g116_train.py",
            "g116_online.py",
            "g116_play.py",
            "g89_audit.py",
            "g98_audit.py",
            PANEL_FILE,
        )
    }


def matched(k):
    plan = schedule("local")
    if set(TEST).intersection(t[1] for group in plan for t in group):
        raise ValueError("evaluation seed in training")
    return plan


def pack(rows):
    return [batch(rows[i : i + 32]) for i in range(0, len(rows), 32)]


@torch.no_grad()
def read(net, menus):
    training = net.training
    net.eval()
    out = {}
    try:
        for h, groups in menus.items():
            result = []
            for b, e, _, mask in groups:
                z, raw = policy(net, b, e, "split")
                prob = torch.stack([raw, z]).masked_fill(~mask, -1e7).softmax(-1)
                skip = (b.cls_kind == 18) & mask
                if not torch.all(skip.sum(1) == 1):
                    raise ValueError("invalid skip")
                result.extend(
                    (p[:, m], s[m])
                    for p, m, s in zip(prob.transpose(0, 1), mask, skip, strict=True)
                )
            out[h] = result
    finally:
        net.train(training)
    return out


def compare(old, new):
    answer = {}
    for h in old:
        rows = list(zip(old[h], new[h], strict=True))
        skip = torch.stack([b[:, mask].squeeze(1) for (_, mask), (b, _) in rows])
        delta = torch.stack([(b - a).abs().sum(1) / 2 for (a, _), (b, _) in rows])
        flips = torch.stack([a.argmax(1) != b.argmax(1) for (a, _), (b, _) in rows])
        answer[h] = {
            "n": len(rows),
            "skip": skip.double().mean(0).tolist(),
            "tv": delta.double().mean(0).tolist(),
            "flips": flips.sum(0).tolist(),
        }
    return answer


class Probe(base.Tutor):
    lock_live = False
    lock_archive = False

    def __init__(self, net):
        super().__init__(net)
        self.menus = {h: pack([repaired(r) for _, r in panel(h)]) for h in HEROES}
        self.prior = read(net, self.menus)

    def learn(self, data, i):
        params = {
            k: p
            for k, p in self.net.named_parameters()
            if k.startswith(SHARED) and p.requires_grad
        }
        if not params or {id(p) for p in params.values()} - {
            id(p) for p in self.params
        }:
            raise ValueError("unexpected optimizer scope")
        before = {}
        joint = read(self.net, self.menus)
        monitor = {
            "entry": compare(self.prior, self.prior),
            "joint": compare(self.prior, joint),
        }
        live = None
        steps = 0

        def guard(opt, args, kwargs):
            nonlocal steps, live
            steps += 1
            if steps == REPEATS + 1:
                before.update({k: p.detach().clone() for k, p in params.items()})
                live = read(self.net, self.menus)
                monitor["live"] = compare(joint, live)
            if self.lock_live if steps <= REPEATS else self.lock_archive:
                for p in params.values():
                    p.grad = None

        handle = self.opt.register_step_pre_hook(guard)
        try:
            stats = super().learn(data, i)
        finally:
            handle.remove()
        if steps != REPEATS + REPLAY or before.keys() != params.keys():
            raise ValueError("wrong phase")
        d = max(float((p.detach() - before[k]).norm()) for k, p in params.items())
        if self.lock_archive != (d == 0):
            raise ValueError("archive mismatch")
        self.prior = read(self.net, self.menus)
        monitor["archive"] = compare(live, self.prior)
        for key, locked in [("live", self.lock_live), ("archive", self.lock_archive)]:
            if locked and any(max(x["tv"]) != 0 for x in monitor[key].values()):
                raise ValueError("isolated build changed")
        return dict(stats, shared_archive_max=d, probe=monitor)


class Split(Probe):
    lock_archive = True


class Private(Split):
    lock_live = True


def run(k, n):
    cls = {"control": Probe, "local": Split, "full": Private}[k]
    with (
        patch.multiple(
            base,
            BASE=BASE,
            schedule=matched,
            Tutor=cls,
            archive=focus.archive,
            sources=sources,
        ),
        patch.object(Practice, "learn", Checked.learn),
        patch.object(g89_collect, "evaluate", mixed),
    ):
        base.run(k, n)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
