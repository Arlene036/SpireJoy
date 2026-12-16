"""Factorial interventions after a user-selected build direction. Diagnostic only."""

import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache

import torch

from effect_rules import DATA, rules_for
from v2_env import load, store
from v2_routes import OUT, jobs, prefix_actor
from v2_signal import V, opt
from v2_train import actor_for, restore

FOCUS = "MASTER_PLANNER"


@cache
def calls():
    return json.loads((DATA / "calls.json").read_text())["calls"]


def components(i):
    flags = set(calls().get(str(i), []))
    flags.update(rule[2] for rule, _ in rules_for(*V[i], False))
    return (
        bool(flags & {"discard", "discard_redraw", "discard_choice"}),
        bool(flags & {"draw", "discard_redraw"}),
        "energy" in flags,
    )


def planned(policy):
    def act(c, p, h, past):
        a = policy(c, p, h, past)
        scores = p["new"].copy()
        for i, k in enumerate(p["kinds"]):
            if k not in (17, 24, 31, 37):
                continue
            idx = opt(p, i)
            discard, draw, energy = components(idx)
            if k in (31, 37) and V[idx][1] == FOCUS:
                scores[i] += 4.0
            elif k == 17:
                scores[i] += (
                    2.6 * discard
                    + 0.35 * draw
                    + 1.2 * energy
                    + 0.8 * (draw and discard)
                )
            elif k == 24:
                scores[i] += 1.6 * discard + 0.6 * energy
        a = max(range(len(scores)), key=scores.__getitem__)
        for key in ("new", "logprob", "v"):
            p.pop(key)
        return a

    return act


def probe(d, actor, margin, discard_bias=0, suppress_floor=-1):
    with subprocess.Popen(
        [
            "target/release/examples/build_agent",
            FOCUS,
            str(margin),
            str(discard_bias),
            str(suppress_floor),
        ],
        stdin=-1,
        stdout=-1,
        stderr=subprocess.DEVNULL,
        text=True,
        env=dict(os.environ, STS2_COMBAT_LOG="1"),
    ) as proc:

        def send(a):
            print(a, file=proc.stdin, flush=True)

        send(f"Silent {d['seed']} greedy")
        path = []
        h = []
        while True:
            p = json.loads(proc.stdout.readline())
            if "outcome" in p:
                assert p["outcome"] in ("won", "lost")
                assert len(p["trace"]) == len(p["evidence"])
                send("done")
                send("quit")
                return dict(p, path=path, seed=d["seed"], role="Silent")
            h.extend(p.pop("history"))
            p["seen"] = len(h)
            p["selected"] = actor("Silent", p, h, path)
            path.append(p)
            send(p["selected"])


def measure(r):
    rows = r["trace"]
    log = r["evidence"]
    turns = lambda pairs: len({(rows[i][0], rows[i][2]) for i in pairs})
    seen = turns(i for i, t in enumerate(rows) if FOCUS in t[9])
    legal = turns(i for i, e in enumerate(log) if e["gap"] is not None)
    played = [i for i, t in enumerate(rows) if t[4] == FOCUS and t[6] == "play"]
    gaps = [e["gap"] for e in log if e["gap"] is not None]
    grants = {}
    auto = []
    for i, e in enumerate(log):
        fight = rows[i][0]
        grants[fight] = max(grants.get(fight, 0), e["n"])
        if i == 0 or rows[i - 1][0] != fight:
            continue
        before = log[i - 1]
        if not before["granted"]:
            continue
        clean = lambda k: k.replace("_", "").upper().removesuffix("CARD")
        allowed = Counter(clean(k) for k in before["granted"])
        discarded = Counter()
        for line in e["events"]:
            if "card: " not in line:
                continue
            card = clean(line.split("card: ")[1].split(",")[0].split(" }")[0])
            if line.startswith("CardDiscarded") and allowed[card]:
                discarded[card] += 1
            if (
                line.startswith("CardPlayStarted")
                and "auto_played: true" in line
                and discarded[card]
            ):
                auto.append([rows[i - 1][10], rows[i - 1][2], card])
                discarded[card] -= 1
    return {
        "seed": r["seed"],
        "win": r["outcome"] == "won",
        "floor": r["floor"],
        "size": len(r["deck"]),
        "seen": seen,
        "legal": legal,
        "plays": len(played),
        "boss": sum(rows[i][1] == "boss" and rows[i][8] == 3 for i in played),
        "redirects": sum(e.get("redirect", False) for e in log),
        "overrides": sum(e["changed"] for e in log),
        "margin": min(gaps) if gaps else None,
        "grants": sum(grants.values()),
        "auto": auto,
    }


def one(job, policy, arm):
    _, d, j, target, _ = job
    s = d["seed"]
    file = OUT / f"probe-{s}-{arm}.gz"
    if not file.exists():
        actor = planned(policy) if arm in ("build", "both") else policy
        margin = 100 if arm in ("play", "both") else 0
        r = probe(d, prefix_actor(d, j, target, actor), margin)
        if arm == "original":
            old = load(OUT / f"谋划专家-{s}-fork.gz")
            assert r["trace"] == old["trace"] and r["deck"] == old["deck"]
        store(file, r)
    r = load(file)
    return dict(arm=arm, **measure(r))


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = actor_for(restore("blend").eval())
    tasks = sorted(jobs("Silent", policy), key=lambda job: job[1]["seed"] != 12966875)
    rows = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        todo = [
            pool.submit(one, job, policy, arm)
            for job in tasks
            for arm in ("original", "build", "play", "both")
        ]
        for f in as_completed(todo):
            rows.append(f.result())
            print(len(rows), rows[-1], flush=True)
            (OUT / "probes.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2)
            )
