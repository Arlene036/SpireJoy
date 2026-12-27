"""Recreate the first uninterrupted training victory and its full set of PPO advantages."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import encode
from g27_train import update
from g31_fresh import suppress_victory
from g53_screen import execute
from g60_rows import policy
from g62_collect import collect
from g62_expand import setup
from g62_gradient import gradient, summarize
from g62_policy import BASE, path
from g62_schedule import get, schedule, tasks
from g62_train import account
from joyrm.settled30 import evaluate
from pulse_reward import Pulse
from v8_collect import digest


def main(n):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    arm = "open"
    plan = schedule(get())
    learner = policy()
    learner.load_state_dict(torch.load(path(arm, 0) / "scratch.pt", weights_only=True))
    opt = torch.optim.Adam(
        [p for p in learner.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    folder = BASE / "first"
    with (BASE / arm / "train.jsonl").open() as f, ThreadPoolExecutor(n) as pool:
        for i, line in enumerate(f):
            row = json.loads(line)
            if learner.export(folder) != row["source"]:
                raise ValueError("could not recover actor")
            batch = tasks(arm, folder, plan, i)
            data = list(pool.map(collect, batch))
            if account(data) != row["cells"]:
                raise ValueError("changed outcomes")
            if any(x["won"] for x, _ in data):
                a, _, _ = gradient(learner, suppress_victory(data), "joint")
                b, m, _ = gradient(learner, data, "win")
                c, _, _ = gradient(learner, data, "joint")
                j = next(j for j, (v, _) in enumerate(data) if v["won"])
                _, h, s, u, cut, _, kind = batch[j]
                if cut:
                    raise ValueError("not continuous")
                cmd, env = setup(folder, h, s, u, "unit", cut)
                g = json.loads(execute(cmd, env).stdout)
                r = evaluate(g, full=True)
                if not r["won"] or r["joy"] != data[j][0]["joy"]:
                    raise ValueError("changed replay")
                bosses = {
                    k: v
                    for k, v in g["bosses"].items()
                    if v["act"] == 3 and v["room"] == "boss"
                }
                if len(bosses) != 2:
                    raise ValueError("missing boss")
                p = Pulse(h)
                score = p.target({"won": True, "bosses": bosses})
                out = {
                    "source": digest(Path(__file__)),
                    "model": row["source"],
                    "batch": i + 1,
                    "task": j,
                    "hero": h,
                    "stratum": kind,
                    "w_active": m,
                    "norms": {k: summarize(a[k], b[k], c[k]) for k in a},
                    "size": len(g["deck"]),
                    "offered": len(g["picks"]),
                    "J": r["joy"],
                    "pulse": score,
                    "cut": p.reference["cut"],
                    "high": int(score >= p.reference["cut"]),
                }
                Path("results/graph62-first.json").write_text(encode(out) + "\n")
                print(out)
                return
            stats = update(learner, opt, data, "joint")
            if any(row[k] != v for k, v in stats.items()):
                raise ValueError("changed optimizer")
    raise ValueError("no win")


if __name__ == "__main__":
    main(int(sys.argv[1]))
