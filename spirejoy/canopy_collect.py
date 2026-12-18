"""Select complementary role contexts before simulation. No outcomes or play labels."""

import argparse
import json
import sys
from collections import Counter
from math import sqrt
from pathlib import Path

import junction_collect as base
from axis_rollout import OPENINGS, actors
from effect_rules import load_vocab
from joyrm.reuse import ReuseRewardModel
from relay_cache import manifest, paths
from v9_collect import ROLES, collect, digest, read
from v9_data import decode

ROOT = Path("runs/canopy")
OUT = ROOT / "branches"
PLAN = ROOT / "plan.json"
PER_CELL = 12


def features(deck, options, recipes):
    """Which reciprocal roles are available to an offer? Identity is used only for equality."""
    cells = set()
    for key, tags in options:
        if not tags:
            cells.add("feature/unknown")
        cells.update("feature/" + tag for tag in tags)
        others = [(k, v) for k, v in deck if k != key]
        for family, recipe in recipes.items():
            anchor, *needs = recipe
            if anchor in tags:
                missing = sum(
                    not any(v.intersection(r.split("|")) for _, v in others)
                    for r in needs
                )
                cells.add(f"core/{family}/{min(2, missing)}")
            for r in needs:
                if tags.intersection(r.split("|")) and any(
                    anchor in v for _, v in others
                ):
                    cells.add(f"support/{family}/{r}")
    return sorted(cells)


def scan():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sts2-pycli/python"))
    from ppo.e2e import contracts as c

    vocab, model = load_vocab(), ReuseRewardModel()
    for s in OPENINGS:
        for role in ROLES:
            files, _ = paths("binary", role, s)
            (g,) = read(files[0])
            picks = {
                idx: (act, options)
                for act, _, options, _, idx in g["picks"]
                if [k for k, _ in options] == [17, 17, 17, 18]
            }
            for row in decode(files[1]):
                idx = row["index"]
                if idx not in picks:
                    continue
                act, options = picks.pop(idx)
                cards = row["cat"][:, c.XC["X_ID_MAIN"]]
                up = row["cat"][:, c.SCTX_SLOTS.index("upgraded")]

                def entry(j, cards=cards, up=up):
                    key = vocab[int(cards[j])][1]
                    return key, set(model.catalog[key][int(up[j] == 1)])

                deck = [
                    entry(j) for j, x in enumerate(row["sec"]) if x == c.SEC["DECK"]
                ]
                offers = [entry(j) for j in row["cls_tok"][:-1]]
                if [vocab[t][1] for k, t in options if k == 17] != [
                    k for k, _ in offers
                ]:
                    raise ValueError("offer mismatch")
                yield {
                    "key": files[0].stem,
                    "idx": idx,
                    "role": role,
                    "act": act,
                    "cells": features(deck, offers, model.recipes),
                }
            if picks:
                raise ValueError("missing public menu")


def choose(rows, taken, limit=PER_CELL):
    """Diminishing returns by feature cell. At most one root per opening/hero."""
    prior = [r for r in rows if taken.get(r["key"]) == r["idx"]]
    if len(prior) != len(taken):
        raise ValueError("old plan changed")
    blocked = set(taken)
    chosen = []
    cells = Counter((r["role"], c) for r in prior for c in r["cells"])
    by = {}
    for r in rows:
        by.setdefault((r["role"], r["act"]), []).append(r)
    for step in range(limit):
        for role in ROLES:
            for p in range(3):
                act = 1 + (p + step) % 3

                def gain(r, role=role):
                    # Common types saturate. Normalization limits multi-tag bias.
                    return sum(1 / (1 + cells[role, c]) for c in r["cells"]) / sqrt(
                        len(r["cells"])
                    )

                eligible = (r for r in by[role, act] if r["key"] not in blocked)
                best = max(eligible, key=gain)
                chosen.append(best)
                blocked.add(best["key"])
                cells.update((role, c) for c in best["cells"])
    return prior, chosen


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest("binary")
    rows = list(scan())
    prior, chosen = choose(rows, base.validate())
    data = {
        "source": digest(Path(__file__)),
        "catalog": digest(Path("joyrm/model.json")),
        "chosen": chosen,
    }
    for role in ROLES:
        for tag, group in (
            ("all", rows),
            ("previous", prior),
            ("next", chosen),
            ("combined", prior + chosen),
        ):
            cnt = Counter(c for r in group if r["role"] == role for c in r["cells"])
            print(
                role,
                tag,
                len(cnt),
                {c: n for c, n in sorted(cnt.items()) if c.startswith("core/")},
            )
    if PLAN.exists() and json.loads(PLAN.read_text()) != data:
        raise ValueError("plan changed")
    PLAN.write_text(json.dumps(data, sort_keys=True) + "\n")


def plan():
    data = json.loads(PLAN.read_text())
    rows = data["chosen"]
    selected = {r["key"]: r["idx"] for r in rows}
    if (
        data["source"] != digest(Path(__file__))
        or data["catalog"] != digest(Path("joyrm/model.json"))
        or len(selected) != 6 * PER_CELL
        or set(selected) & set(base.validate())
        or Counter((r["role"], r["act"]) for r in rows)
        != Counter({(r, a): PER_CELL for r in ROLES for a in range(1, 4)})
    ):
        raise ValueError("invalid coverage schedule")
    return selected


def validate():
    selected = plan()
    if json.loads((OUT / "roots.json").read_text()) != selected or json.loads(
        (OUT / "config.json").read_text()
    ) != ["sweep", *map(digest, [base.PROGRAM, *actors("binary")]), list(OPENINGS)]:
        raise ValueError("wrong collector or source")
    return selected


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--jobs", type=int, default=7)
    args = cli.parse_args()
    if args.plan:
        build()
    else:
        b, c, d = actors("binary")
        collect(
            OUT,
            [b, c],
            OPENINGS,
            "sweep",
            args.jobs,
            roots=plan(),
            actor=base.PROGRAM,
            sparse=True,
            draft=d,
        )
        validate()
