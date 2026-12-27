"""Isolate the first auxiliary update. Check it against the next collector, before policy divergence."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import encode
from g53_audit import infer
from g57_context import soft
from g60_rows import policy
from g62_schedule import stamp
from g62_train import account
from g63_collect import collect
from g63_policy import BASE, REGIMES, path
from g63_ppo import update
from g63_schedule import get, schedule, tasks
from joyrm.scratch27 import reward
from v8_collect import digest


def measure(rows, z):
    value = []
    for row, x in zip(rows, z, strict=True):
        p = soft(row["logits"].astype(float))
        a = soft(x.astype(float))
        q = np.array([reward(b, "joint") for b in row["branches"]])
        rare = (p < 0.01) & (q - q.mean() > 1e-8)
        value.append(
            [
                int(rare.sum()),
                int((a[rare] > p[rare]).sum()),
                (a[rare] - p[rare]).sum(),
                (a - p) @ q,
            ]
        )
    out = np.array(value)
    return {
        "menus": len(out),
        "rare_positive": int(out[:, 0].sum()),
        "raised": int(out[:, 1].sum()),
        "rare_delta_total": float(out[:, 2].sum()),
        "delta_R_mean": float(out[:, 3].mean()),
    }


def compare(pool, plan, keys):
    folder = path("base")
    data = list(pool.map(collect, tasks(keys[0], folder, plan, 0)))
    menus = [r for _, rs in data for r in rs if "branches" in r]
    out = {}
    for k in keys:
        actor = policy("unit")
        actor.load_state_dict(torch.load(folder / "scratch.pt", weights_only=True))
        opt = torch.optim.Adam(
            [p for p in actor.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
        )
        stats = update(actor, opt, data, "joint", REGIMES[k][1])
        with (BASE / k / "train.jsonl").open() as f:
            first, second = json.loads(next(f)), json.loads(next(f))
        with TemporaryDirectory() as t:
            after = actor.export(Path(t))
        if (
            any(first[field] != v for field, v in stats.items())
            or first["cells"] != account(data)
            or second["source"] != after
        ):
            raise ValueError("update mismatch")
        out[k] = {"after": after}
        for tag, flag in (("combat", True), ("draft", False)):
            rows = [r for r in menus if bool(r["is_combat"]) == flag]
            out[k][tag] = measure(rows, infer(actor.eval(), rows, "base"))
        print(k, out[k]["draft"], flush=True)
    return out


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = schedule(get())
    with ThreadPoolExecutor(2) as pool:
        out = {
            "source": digest(Path(__file__)),
            "plan": stamp(plan),
            **compare(pool, plan, ("short", "wide")),
            **compare(pool, plan, ("long", "full")),
        }
    Path("results/graph63-replay.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
