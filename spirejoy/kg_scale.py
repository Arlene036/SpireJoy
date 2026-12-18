"""Matched follow-up with a larger graph weight. No additional imitation loss."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from joyrm.joy16 import Joy16RewardModel
from kg_fit import (
    LIMIT,
    PACKAGE,
    RATES,
    ROUTES,
    START,
    STEPS,
    actor_files,
    batches,
    corrected,
    parent,
    rows_for,
    step,
)
from kg_monitor import evaluate, exposure, instruments
from kg_rank import ranked_logits
from kg_run import ROLES, ROOT, TRAIN, check, config, digest, run, write


def prepare_strong(lam):
    # Match action counts to the first experiment by character and route.
    rows = []
    counts = Counter()
    judge = Joy16RewardModel()
    src = check("parent", lam, True)
    direct = [check("parent", l, True) for l in [0, 1]]
    from v9_data import decode

    for h, role in enumerate(ROLES):
        pay = []
        groups = [[] for _ in range(3)]
        reserve = [[] for _ in range(3)]
        for s in TRAIN:
            views, r, n = rows_for(src, role, s, lam, judge)
            pay.append(r)
            counts.update(runs=1, paid=r, wins=r > 0, draw_checks=n)
            # Counts only. Previous runs provide neither labels nor decisions.
            caps = [20, 12, 24]
            for l in (0, 1):
                lengths = Counter(
                    2 if x["is_combat"] else int(x["dtype"] != 10)
                    for x in decode(direct[l] / f"{role}-{s}.bin")
                    if x["n_classes"] > 1
                )
                caps = [min(m, lengths[k]) for k, m in enumerate(caps)]
            for k, m in enumerate(caps):
                rng = np.random.default_rng([h, s, k, 103])
                idx = rng.choice(len(views[k]), min(m, len(views[k])), replace=False)
                counts[ROUTES[k]] += m
                counts[f"shortfall_{h}_{k}"] += m - len(idx)
                for i, (x, bias) in enumerate(views[k]):
                    target = groups if i in idx else reserve
                    target[k].append(
                        {"route": k, "role": h, "raw": x, "bias": bias, "pay": r}
                    )
        for k, g in enumerate(groups):
            gap = counts[f"shortfall_{h}_{k}"]
            if gap:
                ix = np.random.default_rng([h, k, 421]).choice(
                    len(reserve[k]), gap, replace=False
                )
                g.extend(reserve[k][i] for i in ix)
            for row in g:
                row["adv"] = row["pay"] - (sum(pay) - row["pay"]) / (len(pay) - 1)
                row["weight"] = 0.5 / len(g)
            rms = mean(u["adv"] ** 2 for u in g) ** 0.5
            for u in g:
                u["adv"] /= max(rms, 1e-6)
            rows.extend(g)
    expected = json.loads((ROOT / "guided/summary.json").read_text())["data"]
    if any(counts[k] != expected[k] for k in ROUTES) or len(rows) != sum(
        expected[k] for k in ROUTES
    ):
        raise ValueError("unmatched data budget")
    print(counts, flush=True)
    return rows, counts


def fit(lam):
    name = "ranked" if lam == 3 else "strong"
    import torch

    from loom_net import groups

    torch.set_num_threads(4)
    rows, counts = prepare_strong(lam)
    scores, indices, pairs, values, _ = instruments()
    net = parent()
    train = batches(net, rows)
    parameters = groups(net)
    opt = torch.optim.Adam(
        [{"params": v, "lr": RATES[k]} for k, v in parameters.items()]
    )
    monitor = []
    history = []
    for j in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        z = scores(net)
        monitor.append(evaluate(z, values, indices, pairs))
        record = step(net, train, j < STEPS, ranked_logits if lam == 3 else corrected)
        print(j, record, monitor[-1], flush=True)
        if j == 0 and record["max_log_error"] > 0.003:
            raise ValueError("on-policy check failed")
        if any(x[1] > LIMIT[k] for k, x in zip(ROUTES, record["values"], strict=True)):
            raise ValueError("KL budget")
        history.append(record)
        if j < STEPS:
            opt.step()
    change = {}
    base = parent()
    for label in ("plain", "guided"):
        base.load_state_dict(
            torch.load(
                ROOT / label / "joint.pt", weights_only=True, map_location="cpu"
            )["model"]
        )
        baseline = scores(base)
        change[label] = {}
        for h, ix in indices.items():
            a, b = baseline[ix].argmax(1), z[ix].argmax(1)
            gain = values[ix, b] - values[ix, a]
            change[label][h] = {
                "different": int((a != b).sum()),
                "positive": int((gain > 1e-6).sum()),
                "negative": int((gain < -1e-6).sum()),
            }
    out = ROOT / name
    out.mkdir(exist_ok=True)
    files = actor_files(out)
    for i, f in enumerate(files):
        net.export(f, i == 1, name, draft=i == 2)
    torch.save({"model": net.state_dict()}, out / "joint.pt")
    write(
        out / "summary.json",
        {
            "actors": list(map(digest, files)),
            "start": digest(START),
            "model": digest(PACKAGE),
            "source": digest(Path(__file__)),
            "inputs": config("parent", lam, True),
            "data": counts,
            "history": history,
            "exposure": exposure((lam,)),
            "monitor": monitor,
            "change": change,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "fit", "control", "eval"])
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--rank-only", action="store_true")
    a = parser.parse_args()
    lam = 3 if a.rank_only else 2
    if a.stage == "train":
        run([("parent", lam, True)], a.jobs)
    elif a.stage == "fit":
        fit(lam)
    elif a.stage == "control":
        run([("plain", lam, False)], a.jobs)
    else:
        run(
            [("ranked" if a.rank_only else "strong", s, False) for s in (0, lam)],
            a.jobs,
        )
