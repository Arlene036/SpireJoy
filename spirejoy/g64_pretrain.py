"""Reproduce the entire J-only prefix from a fresh seed and measure first-pass credit.

Positive means the unclipped estimator favors increasing a common skip logit.
This is a directional diagnostic, not an extra policy parameter or training target.
"""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g27_train import update
from g31_fresh import suppress_victory
from g56_play import info
from g56_policy import ARMS, BASE, MID, START
from g56_train import collect, policy
from g57_context import soft
from g61_stages import FOLDERS
from v8_collect import digest


def measure(row, adv):
    p = soft(row["logits"].astype(float))
    skip = row["cls_kind"] == 18
    if skip.sum() != 1 or len(p) < 2:
        return Counter(excluded=1)
    ps = p[skip].item()
    sl = float(skip[row["a"]])
    r = Counter(menus=1, observed=sl, expected=ps)
    if "branches" in row:
        q = np.array([x["joy"] * 0.5 for x in row["branches"]])
        d = q[skip].item() - p @ q
        r.update(
            sweeps=1,
            positive=int(d > 1e-8),
            negative=int(d < -1e-8),
            exact=ps * d,
            margin=d,
            swept_p=ps,
        )
    else:
        r.update(sample=(sl - ps) * adv)
    return r


def summarize(data):
    by = {h: Counter() for h in HEROES}
    n = sum("edge" in v and not v["is_combat"] for _, rows in data for v in rows)
    for j, (m, seq) in enumerate(data):
        adv = (m["joy"] - data[j ^ 1][0]["joy"]) * 0.5
        for r in seq:
            if r["is_combat"] or "edge" not in r:
                continue
            d = measure(r, adv)
            for key in ("sample", "exact"):
                d[key + "_weighted"] = 0.3 * d[key] / n
            by[m["hero"]].update(d)
    return by


def main(n):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor = policy()
    record = info("wide")
    opt = torch.optim.Adam(
        [p for p in actor.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    hist = list(map(json.loads, (BASE / "wide/train.jsonl").read_text().splitlines()))
    history = []
    with TemporaryDirectory() as temp, ThreadPoolExecutor(n) as pool:
        folder = Path(temp)
        for i in range(MID):
            ref = hist[i]
            if ref["phase"] != "pre" or ref["source"] != actor.export(folder):
                raise ValueError(f"actor drift at {i}")
            tasks = [
                (
                    folder,
                    h,
                    START + 8 * i + j,
                    u,
                    ARMS["wide"],
                    {0: "10", 2: "1,2"}.get(j % 4) if u == 1 else None,
                )
                for j in range(8)
                for h in HEROES
                for u in (1, 2)
            ]
            data = list(pool.map(collect, tasks))
            history.append(summarize(data))
            stats = update(actor, opt, suppress_victory(data), "joint")
            if any(ref[k] != v for k, v in stats.items()):
                raise ValueError(f"update drift at {i}")
            if (i + 1) % 8 == 0:
                print(i + 1, history[-1], flush=True)
        if actor.export(folder) != record["weights"][str(MID)]:
            raise ValueError("wrong prefix export")
    expected = FOLDERS["pre"] / "scratch.pt"
    trained = torch.load(expected, weights_only=True)
    if any(not torch.equal(t, trained[k]) for k, t in actor.state_dict().items()):
        raise ValueError("prefix tensor mismatch")
    report = {
        "code": digest(Path(__file__)),
        "prefix": digest(expected),
        "history": record["history"],
        "starts": MID * 32,
        "steps": history,
    }
    Path("results/graph64-pretrain.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
