"""First eligible offers per seed in archived development/training prefixes."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch

from v2_blind import name
from v2_choices import label
from v2_env import ROOT, load, run, store
from v2_train import actor_for, restore

OUT = ROOT / "routes1"
NAMES = {"Ironclad": ("杂耍", "痛殴", "放血"), "Silent": ("谋划专家",)}


def prefixes(role, card):
    paths = [
        p
        for folder in (
            "dev_blend",
            "train_warm",
            "train_p1",
            "train_p2",
            "train_p3",
            "train_open",
        )
        for p in sorted((ROOT / folder).glob(f"{role}-*.gz"))
    ]
    seen = set()
    for path in paths:
        d = load(path)
        if d["soft"] or d["seed"] in seen:
            continue
        for j, p in enumerate(d["path"]):
            if p["act"] != 1 or p["type"] != 10:
                continue
            target = next(
                (
                    i
                    for i, k in enumerate(p["kinds"])
                    if k == 17 and label(p, i) == card
                ),
                None,
            )
            if target is None:
                continue
            seen.add(d["seed"])
            yield d, j, target
            break


def jobs(role, policy):
    for card in NAMES[role]:
        for d, j, target in prefixes(role, card):
            p = d["path"][j]
            a = policy(role, p, d["trace"][: p["seen"]], d["path"][:j])
            if a == target:
                continue
            yield card, d, j, target, a


def prefix_actor(d, j, choice, after):
    def play(c, p, h, path):
        i = len(path)
        if i > j:
            return after(c, p, h, path)
        old = d["path"][i]
        assert (
            h == d["trace"][: old["seen"]]
            and p["tokens"] == old["tokens"]
            and p["actions"] == old["actions"]
        )
        return old["selected"] if i < j else choice

    return play


def trial(job, policy, variant):
    card, d, j, target, a = job
    c, s = d["role"], d["seed"]
    file = OUT / f"{card}-{s}-{variant}.gz"
    b = a if variant == "default" else target
    if not file.exists():
        r = run(c, s, prefix_actor(d, j, b, policy))
        store(file, r)
    r = load(file)
    assert r["path"][j]["selected"] == b
    rows = r["trace"][d["path"][j]["seen"] :]
    plays = [x for x in rows if x[6] == "play" and x[4] and name(x[4]) == card]
    boss = [x for x in plays if x[1] == "boss" and x[8] == 3]
    return {
        "card": card,
        "seed": s,
        "floor": d["path"][j]["floor"],
        "orig": label(d["path"][j], a),
        "variant": variant,
        "win": r["outcome"] == "won",
        "size": len(r["deck"]),
        "plays": len(plays),
        "late": len(boss),
        "seen": len({(x[0], x[2]) for x in rows if any(name(k) == card for k in x[9])}),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = actor_for(restore("blend").eval())
    OUT.mkdir(exist_ok=True)
    tasks = list(jobs("Silent", policy)) + list(jobs("Ironclad", policy))
    print(Counter(t[0] for t in tasks), flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=7) as pool:
        todo = [
            pool.submit(trial, job, policy, v)
            for job in tasks
            for v in ("default", "fork")
        ]
        for f in as_completed(todo):
            rows.append(f.result())
            print(len(rows), len(todo), rows[-1], flush=True)
            (OUT / "summary.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2)
            )
