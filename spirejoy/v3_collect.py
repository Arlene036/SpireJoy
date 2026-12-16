"""Paired combat exploration. Experimental interventions are training data only."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch

from v2_choices import intervention
from v2_env import load, store
from v2_routes import OUT, jobs, prefix_actor
from v2_signal import V, opt
from v2_train import actor_for, restore
from v3_data import D, labels


def rollout(d, actor, focus, margin):
    with subprocess.Popen(
        ["target/release/examples/build_agent", focus, str(margin)],
        stdin=-1,
        stdout=-1,
        text=True,
    ) as proc:

        def send(x):
            print(x, file=proc.stdin, flush=True)

        send(f"{d['role']} {d['seed']} greedy")
        path = []
        h = []
        while True:
            p = json.loads(proc.stdout.readline())
            if "outcome" in p:
                assert p["outcome"] in ("won", "lost")
                assert len(p["trace"]) == len(p["evidence"])
                send("done")
                send("quit")
                return dict(p, path=path, seed=d["seed"], role=d["role"], focus=focus)
            h.extend(p.pop("history"))
            p["seen"] = len(h)
            p["selected"] = actor(d["role"], p, h, path)
            path.append(p)
            send(p["selected"])


def one(task, policy):
    card, d, j, b, _ = task
    s = d["seed"]
    focus = V[opt(d["path"][j], b)][1]
    f = D / f"combat/{s}-{focus}.gz"
    if not f.exists():
        r = rollout(d, prefix_actor(d, j, b, policy), focus, 18)
        store(f, r)
    r = load(f)
    orig = load(OUT / f"{card}-{s}-fork.gz")
    return (
        s,
        focus,
        orig["outcome"],
        r["outcome"],
        sum(e["changed"] for e in r["evidence"]),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    policy = actor_for(restore("blend").eval())
    for d, j, b in labels():
        if d["role"] == "Ironclad":
            result = intervention((d, "base", j, b, "选牌"), policy)
            print(result, flush=True)
            (D / "alternative.json").write_text(json.dumps(result, ensure_ascii=False))
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = list(jobs("Ironclad", policy))
        fs = [pool.submit(one, t, policy) for t in tasks]
        for i, f in enumerate(as_completed(fs), 1):
            print(i, len(tasks), f.result(), flush=True)
