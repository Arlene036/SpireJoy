"""Train two joint arms matched to Blend, varying only offline combat practice."""

import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g89_collect
import g110_train as base
from g26_eval import HEROES
from g91_policy import SHARED
from g92_policy import REPEATS
from g106_train import REPLAY, extract, manifest
from g111_rescue import mixed
from g111_rescue import sources as previous
from g111_train import schedule
from g112_bank import BASE, file
from g112_entries import collect, path, target
from v8_collect import digest
from v9_data import decode

TEACHER = "saving"
FITS = {"focus": "local", "split": "full"}


def sources(k):
    if k not in FITS.values():
        raise ValueError("unknown fit")
    return previous("blend") | {
        str(p): digest(Path(p))
        for p in [
            "GRAPH112_PLAN.md",
            "g112_train.py",
            "g112_bank.py",
            "g112_entries.py",
            file("train"),
            path("train", TEACHER),
        ]
    }


def archive():
    pool = defaultdict(list)
    for m in manifest(False):
        for v, a, _, win, _ in extract(m):
            key = m["hero"], a > 1
            if a == 1:
                pool[key].append((v, win))
            else:
                pool.setdefault(key, [])
    for r in collect("train", TEACHER):
        src = target(TEACHER, r["opening"])
        if digest(src) != r["data"] or r["cap"]:
            raise ValueError("invalid self-play")
        tags = {i: (act, w) for i, act, w in r["tags"]}
        for v in decode(src):
            if not v["is_combat"] or v["n_classes"] < 2:
                continue
            act, w = tags.pop(v["index"])
            if act != 2:
                continue
            # Search logits are the target. Neither the sampled index nor
            # victory in this particular fight selects a demonstration.
            v["logits"] = v["logits"] * np.float32(0.30)
            if not np.isfinite(v["logits"]).all():
                raise ValueError("bad target")
            v["a"] = 0
            pool[r["hero"], True].append((v, w))
        if tags:
            raise ValueError("missing target")
    if set(pool) != {(h, x) for h in HEROES for x in (True, False)} or any(
        len(g) < 16 for g in pool.values()
    ):
        raise ValueError("archive composition")
    print(
        "warmup and late group sizes", {k: len(v) for k, v in pool.items()}, flush=True
    )
    return list(pool.values())


class Tutor(base.Tutor):
    isolate = False

    def learn(self, data, i):
        params = {
            k: p
            for k, p in self.net.named_parameters()
            if k.startswith(SHARED) and p.requires_grad
        }
        before = {}
        shared_ids = {id(p) for p in params.values()}
        if not shared_ids or shared_ids - {id(p) for p in self.params}:
            raise ValueError("unexpected optimizer scope")
        steps = 0

        def guard(opt, args, kwargs):
            nonlocal steps
            steps += 1
            if steps == REPEATS + 1:
                before.update({k: p.detach().clone() for k, p in params.items()})
            if self.isolate and steps > REPEATS:
                for p in params.values():
                    p.grad = None

        handle = self.opt.register_step_pre_hook(guard)
        try:
            stats = super().learn(data, i)
        finally:
            handle.remove()
        if steps != REPEATS + REPLAY or before.keys() != params.keys():
            raise ValueError("wrong phase")
        delta = {k: float((p.detach() - before[k]).norm()) for k, p in params.items()}
        if self.isolate != (max(delta.values()) == 0):
            raise ValueError("encoder mismatch")
        return dict(stats, shared_archive_max=max(delta.values()))


class Isolated(Tutor):
    isolate = True


def train(key, n):
    k = FITS[key]
    with (
        patch.multiple(
            base,
            BASE=BASE,
            sources=sources,
            schedule=schedule,
            archive=archive,
            Tutor=Isolated if key == "split" else Tutor,
        ),
        patch.object(g89_collect, "evaluate", mixed),
    ):
        base.run(k, n)


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
