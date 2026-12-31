"""Local optimizer interventions. No combat transfer, parameter promotion or panel fitting."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import g73_policy as ppo
import g89_collect
import g89_policy
import g110_train as base
from g26_eval import HEROES, encode
from g89_audit import panel
from g98_audit import repaired
from g111_rescue import mixed
from g116_train import BASE, compare, matched, pack, read, sources
from v8_collect import digest

MODES = ("joint", "no_cards", "no_fights", "no_stop", "no_draft_pairs", "no_aux")
RESULT = Path("results/graph116-shadow.json")


def variant(mode):
    if mode not in MODES:
        raise ValueError(mode)

    class Learner(g89_policy.Ordering):
        def __init__(self, net, opt, cards, groups, *, stops):
            super().__init__(
                net,
                opt,
                [] if mode in ("no_cards", "no_aux") else cards,
                {"combat": []} if mode in ("no_fights", "no_aux") else groups,
                stops=[] if mode in ("no_stop", "no_aux") else stops,
            )

    return Learner


def update(mode, parent, samples, i, records, menus, prior):
    net = deepcopy(parent).train()
    opt = torch.optim.Adam(
        (p for p in net.parameters() if p.requires_grad), lr=0.00035, eps=1e-6
    )
    terms = ppo.draft_terms

    def filter_terms(*args):
        x = terms(*args)
        return None if mode in ("no_draft_pairs", "no_aux") else x

    with (
        patch.object(g89_policy, "Ordering", variant(mode)),
        patch.object(ppo, "draft_terms", filter_terms),
    ):
        r = base.joint(net, opt, base.keep(samples), parent, {}, i, "full", records)
    if r["maxerr"] > 5e-4 or not r["steps"]:
        raise ValueError("invalid ratio")
    return {
        "steps": r["steps"],
        "error": r["maxerr"],
        "menus": compare(prior, read(net, menus)),
    }


def summary(rows):
    out = {}
    for h in HEROES:
        out[h] = {}
        for k in MODES:
            changes = []
            for row in rows:
                entry = row["before"][h]["skip"][1]
                result = row[k]["menus"][h]
                changes.append(
                    [result["skip"][1] - entry, result["tv"][1], result["flips"][1]]
                )
            arr = np.asarray(changes)
            out[h][k] = {
                "skip_delta": float(arr[:, 0].mean()),
                "more_skip": int(sum(arr[:, 0] > 0)),
                "tv": float(arr[:, 1].mean()),
                "flips": float(arr[:, 2].mean()),
            }
    return out


def run(n):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parent = base.read_net(base.PARENT).eval()
    plan = matched("control")
    records = base.load()
    menus = {h: pack([repaired(r) for _, r in panel(h)]) for h in HEROES}
    prior = read(parent, menus)

    def sampler(*a, **kw):
        c, e = base.configured(*a, **kw)
        base.configure(c, e, "long")
        base.original_route(e, "full")
        return c, e

    rows = []
    observed = json.loads((BASE / "control/train.jsonl").read_text().splitlines()[0])
    with (
        TemporaryDirectory() as tmp,
        patch.object(g89_collect, "configured", sampler),
        patch.object(g89_collect, "evaluate", mixed),
        ThreadPoolExecutor(n) as pool,
    ):
        current = Path(tmp) / "current"
        if parent.export(current) != observed["source"]:
            raise ValueError("wrong parent")
        for i in range(104, 110):
            data = list(pool.map(base.rollout, base.jobs(current, plan, i)))
            item = {"before": compare(prior, prior)}
            for mode in MODES:
                item[mode] = update(mode, parent, data, i, records, menus, prior)
            if (
                i == 104
                and item["joint"]["menus"] != observed["transfer"]["probe"]["joint"]
            ):
                raise ValueError("different joint replay")
            rows.append(item)
            print(i, summary(rows), flush=True)
    RESULT.write_text(
        encode(
            {
                "inputs": sources("control"),
                "script": digest(Path(__file__)),
                "rows": rows,
                "average": summary(rows),
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
