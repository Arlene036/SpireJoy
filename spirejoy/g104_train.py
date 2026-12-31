"""Factorial ablation of combat transfer scope and train-only Act 2 restarts."""

import sys
from collections import Counter
from pathlib import Path
from random import Random
from unittest.mock import patch

import torch

import g102_train as parent
from g26_eval import HEROES
from g26_model import batch
from g88_policy import PRIVATE
from g92_policy import REPEATS, SIZE, Practice, losses
from g102_schedule import schedule as original
from g104_screen import BASE, INDEX, TEST, candidates, records
from v8_collect import digest

NEW = ("private", "hard", "full")
SCOPE = ("private", "full")
SCREEN = ("hard", "full")
source_parent = parent.sources


def schedule(k):
    if k not in (*NEW, "control"):
        raise ValueError(k)
    plan = original("full")
    if k not in SCREEN:
        return plan
    items = records()
    histories = list(candidates())
    suffix = plan[104:]
    for h in HEROES:
        # Do not import any action, label or score from the screened continuations.
        rng = Random(104091)
        eligible = [
            (r, x)
            for r, x in zip(items, histories, strict=True)
            if r[0] == h and not r[-1]
        ]
        rng.shuffle(eligible)
        options = {}
        for r, x in sorted(eligible, key=lambda p: p[0][5:7], reverse=True):
            options.setdefault(r[1], x)
        chosen = list(options.values())[: len(suffix)]
        if len(chosen) != len(suffix):
            raise ValueError("insufficient independent openings")
        for _ in range(1000):
            rng.shuffle(chosen)
            if all(
                x[1] not in {u[1] for u in b if u[0] == h and u[2] != "lead2"}
                for b, x in zip(suffix, chosen, strict=True)
            ):
                break
        else:
            raise ValueError("colliding training states")
        for b, (_, opening, _, at, cut) in zip(suffix, chosen, strict=True):
            (row,) = [x for x in b if x[0] == h and x[2] == "lead2"]
            if at != len(cut) or opening in TEST:
                raise ValueError("unexpected history")
            row[1], row[3] = opening, cut
    return plan


class PrivateTransfer:
    """Distill only through combat block 2, final norm and its readout."""

    def __init__(self, net):
        self.net = net
        self.params = [
            p
            for k, p in net.named_parameters()
            if k.startswith(PRIVATE) and p.requires_grad
        ]
        self.opt = torch.optim.Adam(self.params, lr=0.0005, eps=1e-6)

    def learn(self, data, i):
        rows = []
        counts = Counter()
        for (a, u), (b, v) in zip(data[::2], data[1::2], strict=True):
            if a["raw"] != b["raw"]:
                raise ValueError("unpaired search")
            counts["pairs_raw"] += int(a["raw"])
            for r in u + v:
                if not r["is_combat"]:
                    continue
                if a["raw"] == ("edge" in r) or a["raw"] == ("solved89" in r):
                    raise ValueError("wrong combat source")
                counts["raw" if a["raw"] else "assisted"] += 1
                if not a["raw"] and r["solved89"]:
                    rows.append(
                        {k: v for k, v in r.items() if k not in ("edge", "branches")}
                    )
        if not rows:
            raise ValueError("empty teacher")
        rng = Random(89000 + i)
        net = self.net
        before = {k: p.detach().clone() for k, p in net.named_parameters()}
        net.zero_grad(set_to_none=True)
        fits, card = [], []
        opportunities = 0
        for _ in range(REPEATS):
            b, e, z, mask = batch(rng.sample(rows, min(SIZE, len(rows))))
            if e.any() or not b.is_combat.all():
                raise ValueError("expected raw combat batch")
            self.opt.zero_grad(set_to_none=True)
            old, extra, n = losses(net(b, e), z, mask, b.cls_kind)
            obj = old + extra
            obj.backward(inputs=self.params)
            torch.nn.utils.clip_grad_norm_(self.params, 0.5, error_if_nonfinite=True)
            self.opt.step()
            fits.append(float(obj.detach()))
            card.append(float(extra.detach()))
            opportunities += int(n)
        net.zero_grad(set_to_none=True)
        changed = [
            k for k, p in net.named_parameters() if not torch.equal(before[k], p)
        ]
        if not changed or any(not k.startswith(PRIVATE) for k in changed):
            raise ValueError("invalid transfer scope")
        return dict(
            counts,
            eligible=len(rows),
            loss=fits,
            conditional=card,
            opportunities=opportunities,
            updated=changed,
        )


def sources(k):
    files = source_parent("full")
    paths = [
        "GRAPH104_PLAN.md",
        "g104_train.py",
        "g104_screen.py",
        "g88_policy.py",
        "g91_policy.py",
    ]
    if k in SCREEN:
        paths.append(INDEX)
    return files | {str(p): digest(Path(p)) for p in paths}


def train(k, n):
    if k not in NEW:
        raise ValueError(k)
    with patch.multiple(
        parent,
        BASE=BASE,
        TEST=TEST,
        NEW=NEW,
        route=lambda e, x: base_route(e, "full"),
        schedule=schedule,
        Practice=PrivateTransfer if k in SCOPE else Practice,
        sources=sources,
    ):
        parent.run(k, n)


base_route = parent.route
if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
