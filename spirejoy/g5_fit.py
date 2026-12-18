"""Train with graph-guided behavior. Keep the parent's full-menu ranking data fixed."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from g4_data import load, suffixes, targets
from g4_fit import order, safe, signature
from g5_run import NAMES, audit, check, config
from joy16_rewards import PACKAGE
from joyrm.joy16 import Joy16RewardModel
from kg_fit import RATES, ROUTES, START, STEPS, actor_files, batches, parent, step
from kg_monitor import probabilities
from kg_rank import ranked_logits
from kg_run import ROLES, ROOT, TRAIN, digest, read, write
from prism_cache import draw, stream
from v9_data import decode


def collect(src, mode, hero, s, judge, track):
    path = src / f"{hero}-{s}.gz"
    (g,) = read(path)
    menus = audit(g, mode, True)
    ticks = stream(s ^ (0x9ABA60F if hero == "Silent" else 0x1EDC344))
    coins = [next(ticks) for _ in range(g["end"])]
    for (act, _, offers, c, i), (_, _, delta, raw) in zip(
        g["picks"], g.pop("kg"), strict=True
    ):
        if len(offers) < 2:
            continue
        z = menus[i][1]
        without = np.array(raw, np.float32) / 1.5
        before = draw(without, coins[i])
        p, q = probabilities(z), probabilities(without)
        if draw(z, coins[i]) != c or offers[before][0] != offers[c][0]:
            raise ValueError("sample or skip mismatch")
        for j, (kind, _) in enumerate(offers):
            if kind == 18 and abs(p[j] - q[j]) > 1e-6:
                raise ValueError("skip probability changed")
        record = {
            "menus": 1,
            "changed": int(before != c),
            "influenced": int(
                np.ptp(
                    [
                        x
                        for x, (kind, _) in zip(delta, offers, strict=True)
                        if kind == 17
                    ]
                    or [0]
                )
                > 0
            ),
            "tv": float(abs(p - q).sum() / 2),
        }
        track["all"].update(record)
        track[str(act)].update(record)
    pay = judge.evaluate(g)["reward"]
    if (pay > 0) != g["won"]:
        raise ValueError("invalid outcome")
    grouped = [[], [], []]
    count = 0
    for x in decode(path.with_suffix(".bin")):
        i = x["index"]
        count += 1
        if draw(x["logits"], coins[i]) != x["a"]:
            raise ValueError("RNG drift")
        k = 2 if x["is_combat"] else int(x["dtype"] != 10)
        if k == 0:
            delta, z, c = menus.pop(i)
            if not np.allclose(x["logits"], z, atol=1e-5, rtol=0) or x["a"] != c:
                raise ValueError("bad stored action")
        else:
            delta = np.zeros_like(x["logits"])
        if x["n_classes"] > 1:
            grouped[k].append((x, delta))
    if menus:
        raise ValueError("missing sample")
    track["all"].update(runs=1, wins=g["won"], actions=count, paid=pay)
    return grouped, pay


def on_policy(net, mode):
    judge = Joy16RewardModel()
    src = check("parent", mode, True)
    logs = {h: {k: Counter() for k in ("all", "1", "2", "3")} for h in ROLES}
    items = []
    for h, hero in enumerate(ROLES):
        ys = []
        for s in TRAIN:
            views, pay = collect(src, mode, hero, s, judge, logs[hero])
            ys.append(pay)
            for k, cap in enumerate([None, 12, 24]):
                rng = np.random.default_rng([h, s, k, 103])
                n = len(views[k])
                for i in rng.choice(n, min(cap or n, n), replace=False):
                    x, d = views[k][i]
                    items.append(
                        {"route": k, "role": h, "raw": x, "bias": d, "pay": pay}
                    )
        for k in range(3):
            rows = [r for r in items if r["route"] == k and r["role"] == h]
            logs[hero]["all"][ROUTES[k]] = len(rows)
            adv = np.array(
                [r["pay"] - (sum(ys) - r["pay"]) / (len(ys) - 1) for r in rows]
            )
            adv /= max(float(np.mean(adv**2) ** 0.5), 1e-6)
            for row, a in zip(rows, adv, strict=True):
                row.update(weight=0.5 / len(rows), adv=float(a))
    return batches(net, items), logs


def fit(mode, fork):
    import torch

    from loom_net import groups

    label = NAMES[mode]
    net = parent()
    parts, logs = on_policy(net, mode)
    print(label, logs, flush=True)
    opt = torch.optim.Adam(
        [{"params": v, "lr": RATES[k]} for k, v in groups(net).items()]
    )
    history = []
    for j in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        row = step(net, parts, j < STEPS, ranked_logits)
        if j == 0 and row["max_log_error"] > 0.003 or not safe(row):
            raise ValueError((label, "log replay or KL", row))
        row["order"] = order(net, fork, j < STEPS)
        print(label, j, row, flush=True)
        history.append(row)
        if j < STEPS:
            opt.step()
    out = ROOT / label
    out.mkdir(exist_ok=True)
    files = actor_files(out)
    for i, path in enumerate(files):
        net.export(path, i == 1, label, draft=i == 2)
    torch.save({"model": net.state_dict()}, out / "joint.pt")
    write(
        out / "summary.json",
        {
            "actors": list(map(digest, files)),
            "start": digest(START),
            "model": digest(PACKAGE),
            "source": {
                f: digest(Path(f))
                for f in (
                    "g5_fit.py",
                    "g5_run.py",
                    "kg_fit.py",
                    "g4_data.py",
                    "g4_fit.py",
                    "kg_rank.py",
                )
            },
            "inputs": config("parent", mode, True),
            "collection": signature(),
            "data": logs,
            "history": history,
        },
    )


def main(modes, wait):
    import time

    import torch

    torch.set_num_threads(3)
    common, _, pay, log = load(parent())
    targets(common, pay, suffixes(log), 1)
    fork = [b for b in common if b["pref"] is not None]
    for mode in modes:
        src = check("parent", mode, True)
        while wait and len(list(src.glob("*.gz"))) < len(ROLES) * len(TRAIN):
            time.sleep(3)
        fit(mode, fork)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("modes", nargs="*")
    cli.add_argument("--wait", action="store_true")
    args = cli.parse_args()
    main(args.modes or NAMES, args.wait)
