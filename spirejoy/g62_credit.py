"""Trace full-run victory credit through every mixed-restart update."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import encode, identity
from g27_train import update
from g31_fresh import suppress_victory
from g60_rows import policy
from g62_collect import collect
from g62_gradient import gradient, summarize
from g62_policy import BASE, STEPS, info, path
from g62_schedule import get, schedule, stamp, tasks
from g62_train import account
from v8_collect import digest


def main(n):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    arm = "full"
    m = info(arm)
    plan = schedule(get())
    if m["schedule"] != stamp(plan):
        raise ValueError("changed schedule")
    net = policy()
    net.load_state_dict(torch.load(path(arm, 0) / "scratch.pt", weights_only=True))
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    d = BASE / "credit"
    rows = (BASE / arm / "train.jsonl").read_text().splitlines()
    records = []
    totals = Counter()
    with ThreadPoolExecutor(n) as pool:
        for i, line in zip(range(STEPS), rows, strict=True):
            row = json.loads(line)
            initial = net.export(d)
            if initial != row["source"]:
                raise ValueError("could not reconstruct weights")
            data = list(pool.map(collect, tasks(arm, d, plan, i)))
            if account(data) != row["cells"]:
                raise ValueError("outcome mismatch")
            w, count, _ = gradient(net, data, "win")
            totals.update(count)
            record = {"batch": i + 1, "active": count, "model": initial}
            if sum(count.values()):
                j, _, _ = gradient(net, suppress_victory(data), "joint")
                both, _, _ = gradient(net, data, "joint")
                record["norms"] = {k: summarize(j[k], w[k], both[k]) for k in w}
            records.append(record)
            stats = update(net, opt, data, "joint")
            if any(row[k] != v for k, v in stats.items()):
                raise ValueError("PPO mismatch")
            print(i + 1, count, flush=True)
    if net.export(d) != identity(path(arm)):
        raise ValueError("final policy drift")
    out = {
        "source": digest(Path(__file__)),
        "training": digest(BASE / arm / "training.json"),
        "totals": totals,
        "records": records,
    }
    Path("results/graph62-credit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
