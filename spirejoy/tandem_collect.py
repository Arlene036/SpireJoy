"""Select new training forks by functional coverage before reading outcomes."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import canopy_collect
import junction_collect
from axis_rollout import OPENINGS, actors
from effect_rules import load_vocab
from joyrm import RewardModel
from junction_data import write
from relay_cache import paths
from v9_collect import ROLES, collect, digest, read
from v9_data import decode

ROOT = Path("runs/tandem")
PLAN = ROOT / "plan.json"
OUT = ROOT / "forks"
PER_ROLE = 8


def capacity(deck, offers, recipes):
    """Offer identity is used only to exclude self-support. Require all roles."""
    scores = {}
    for k, tags in offers:
        for family, recipe in recipes.items():
            anchor, *needs = recipe
            if anchor not in tags:
                continue
            by_role = [
                sum(
                    n
                    for other, ts, n in deck
                    if k != other and ts.intersection(r.split("|"))
                )
                / recipe[r]
                for r in needs
            ]
            if min(by_role) > 0:
                scores[family] = max(scores.get(family, 0), min(1.5, min(by_role)))
    return scores


def scan():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sts2-pycli/python"))
    from ppo.e2e import contracts as c

    v, judge = load_vocab(), RewardModel()
    for seed in OPENINGS:
        for role in ROLES:
            files, _ = paths("binary", role, seed)
            (main,) = read(files[0])
            menus = {
                i: (act, options)
                for act, _, options, _, i in main["picks"]
                if [a for a, _ in options] == [17, 17, 17, 18]
            }
            for r in decode(files[1]):
                idx = r["index"]
                if idx not in menus:
                    continue
                act, options = menus.pop(idx)

                def entry(j, r=r):
                    k = v[int(r["cat"][j, c.XC["X_ID_MAIN"]])][1]
                    up = int(r["cat"][j, c.SCTX_SLOTS.index("upgraded")] == 1)
                    return k, set(judge.catalog[k][up])

                deck = [
                    (*entry(j), round(5 * float(r["cont"][j, c.SCTX_C["COUNT"]])))
                    for j, z in enumerate(r["sec"])
                    if z == c.SEC["DECK"]
                ]
                offers = [entry(j) for j in r["cls_tok"][:-1]]
                if [v[t][1] for a, t in options[:-1]] != [k for k, _ in offers] or any(
                    n <= 0 for _, _, n in deck
                ):
                    raise ValueError("misaligned deck or menu")
                yield {
                    "key": files[0].stem,
                    "role": role,
                    "idx": idx,
                    "act": act,
                    "support": capacity(deck, offers, judge.recipes),
                }
            if menus:
                raise ValueError("missing reward state")


def choose(rows, prior, count=PER_ROLE):
    covered = Counter()
    for r in rows:
        if prior.get(r["key"]) == r["idx"]:
            covered.update((r["role"], f) for f in r["support"])
    chosen = []
    used = set()
    for _ in range(count):
        for role in ROLES:

            def score(r):
                return max(
                    q / (1 + covered[r["role"], f]) for f, q in r["support"].items()
                )

            selected = max(
                (
                    r
                    for r in rows
                    if r["role"] == role
                    and r["key"] not in used
                    and r["support"]
                    and prior.get(r["key"]) != r["idx"]
                ),
                key=score,
            )
            used.add(selected["key"])
            covered.update((role, f) for f in selected["support"])
            chosen.append(selected)
    return chosen


def signature():
    return [
        digest(Path(__file__)),
        digest(Path("joyrm/model.json")),
        digest(junction_collect.PROGRAM),
        *map(digest, actors("binary")),
    ]


def schedule():
    ROOT.mkdir(exist_ok=True)
    previous = junction_collect.validate() | canopy_collect.validate()
    if not PLAN.exists():
        selected = choose(list(scan()), previous)
        write(PLAN, {"chosen": selected, "sources": signature()})
    data = json.loads(PLAN.read_text())
    roots = {r["key"]: r["idx"] for r in data["chosen"]}
    if (
        data["sources"] != signature()
        or Counter(k.split("-")[0] for k in roots)
        != Counter(dict.fromkeys(ROLES, PER_ROLE))
        or any(previous.get(k) == i for k, i in roots.items())
    ):
        raise ValueError("stale or invalid fork plan")
    return roots


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    roots = schedule()
    print("roots", roots, flush=True)
    b, c, d = actors("binary")
    collect(
        OUT,
        [b, c],
        OPENINGS,
        "sweep",
        args.jobs,
        roots=roots,
        actor=junction_collect.PROGRAM,
        sparse=True,
        draft=d,
    )
