"""Early exploration on a locked prefix from each training game. No named targets."""

import json
import sys
from collections import Counter

import torch

from v2_env import ROLES, batch, load, run, store
from v2_signal import opt
from v2_train import digest
from v4_data import TRAIN, D
from v4_net import tags
from v4_train import AGENT, BATCH, actor, fingerprint, guard, restore


def origin(meta, c, i, s):
    before = meta["ppo"][i // BATCH]["producer"]
    d = load(D / "train" / before / f"{c}-{s}.gz")
    if (d["producer"], d["role"], d["seed"]) != (before, c, s):
        raise ValueError("Unverified training source")
    return d


def signatures(p):
    table, _ = tags()
    return {tuple(table[opt(p, i)]) for i, k in enumerate(p["kinds"]) if k == 17}


def select(rows):
    # Inspect public inputs only. Each seed receives the same fork budget.
    freq = Counter(sig for menus in rows for _, p in menus for sig in signatures(p))
    return [
        min(menus, key=lambda jp: (min(freq[s] for s in signatures(jp[1])), jp[0]))[0]
        if menus
        else None
        for menus in rows
    ]


def schedule(meta):
    for c in ROLES:
        menus = []
        for i, s in enumerate(TRAIN):
            d = origin(meta, c, i, s)
            menus.append(
                [
                    (j, p)
                    for j, p in enumerate(d["path"])
                    if p["type"] == 10
                    and p["floor"] <= 16
                    and 17 in p["kinds"]
                    and len(p["actions"]) >= 2
                ]
            )
        for i, j in enumerate(select(menus)):
            if j is not None:
                yield c, i, j


def validate(d, policy_id, j):
    group = [d, *d["siblings"]]
    p = d["path"][j]
    if not p.get("saved") or d["producer"] != policy_id or d["agent"] != digest(AGENT):
        raise ValueError("Wrong fork origin")
    acts = []
    for e in group:
        q = e["path"][j]
        if (
            q["tokens"] != p["tokens"]
            or q["actions"] != p["actions"]
            or e["events"][: p["seen"]] != d["events"][: p["seen"]]
        ):
            raise ValueError("Different observations")
        acts.append(q["selected"])
    if sorted(acts) != list(range(len(p["actions"]))):
        raise ValueError("Incomplete continuation set")
    return group


def collect():
    sys.addaudithook(guard)
    torch.set_num_threads(1)
    model = restore()
    policy = actor(model)
    stamp = fingerprint(model)
    meta = json.loads((D / "training.json").read_text())
    if meta["fingerprint"] != stamp:
        raise ValueError("Unexpected policy")

    def one(c, i, j):
        s = TRAIN[i]
        path = D / "train" / "early" / stamp / f"{c}-{s}.gz"
        if not path.exists():
            data = origin(meta, c, i, s)

            def decision(role, p, h, past):
                if len(past) <= j:
                    src = data["path"][len(past)]
                    if src["tokens"] != p["tokens"] or src["actions"] != p["actions"]:
                        raise ValueError("Replay divergence")
                    if len(past) < j:
                        return src["selected"]
                return policy(role, p, h, past)

            d = run(
                c,
                s,
                decision,
                soft=data["soft"],
                fork=lambda p, past: len(past) == j,
                observe=True,
            )
            store(path, dict(d, producer=stamp, split=j, agent=digest(AGENT)))
        d = load(path)
        group = validate(d, stamp, j)
        return c, i, j, len(group), sum(e["outcome"] == "won" for e in group)

    batch(one, list(schedule(meta)), 2)


if __name__ == "__main__":
    collect()
