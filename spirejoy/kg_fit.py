"""On-policy PPO with an immutable graph prior and independent JoyRM payment."""

from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from joy16_rewards import PACKAGE
from joyrm.joy16 import Joy16RewardModel
from junction_data import write
from kg_run import ROOT, TRAIN, check, config, inspect
from loom_cache import encode
from loom_fit import LIMIT, MASS, PENALTY
from prism_cache import ROUTES, draw, stream
from soft_fit import actor_files
from v9_collect import ROLES, digest, read
from v9_data import decode

START = Path("runs/joy16/joy16/joint.pt")
RATES = {"draft": 0.002, "build": 0.00008, "combat": 0.000025}
ARMS = ("plain", "guided")
STEPS = 3


def parent():
    import torch

    from switch_fit import restore

    net = restore()[0]
    net.load_state_dict(
        torch.load(START, weights_only=True, map_location="cpu")["model"]
    )
    net.eval()
    return net


def rows_for(src, role, s, lam, judge):
    path = src / f"{role}-{s}.gz"
    (g,) = read(path)
    menus = inspect(g, lam, True)
    # The rule model has no access to the graph, offsets or behavior logits.
    g.pop("kg")
    r = judge.evaluate(g)["reward"]
    if (r > 0) != g["won"]:
        raise ValueError("invalid terminal return")
    rows = list(decode(path.with_suffix(".bin")))
    grouped = [[], [], []]
    rng = stream(s ^ (0x9ABA60F if role == "Silent" else 0x1EDC344))
    ticks = [next(rng) for _ in range(g["end"])]
    used = set()
    for x in rows:
        i = x["index"]
        k = 2 if x["is_combat"] else int(x["dtype"] != 10)
        if draw(x["logits"], ticks[i]) != x["a"]:
            raise ValueError(("bad sampling", role, s, i))
        if not k:
            delta, z, a = menus[i]
            if (
                not np.allclose(x["logits"], z, atol=1e-5 if lam == 3 else 2e-6, rtol=0)
                or a != x["a"]
            ):
                raise ValueError("behavior drift")
            used.add(i)
        else:
            delta = np.zeros_like(x["logits"])
        if x["n_classes"] > 1:
            grouped[k].append((x, lam * delta))
    if used != menus.keys():
        raise ValueError("lost a legal set")
    return grouped, r, len(rows)


def prepare():
    """Share the number of samples per opening, role and route across arms."""
    judge = Joy16RewardModel()
    src = [check("parent", i, True) for i in range(2)]
    items = [[], []]
    log = [Counter(), Counter()]
    for h, role in enumerate(ROLES):
        ys = [[], []]
        for s in TRAIN:
            pair = [rows_for(src[i], role, s, i, judge) for i in range(2)]
            for m, (_, r, count) in enumerate(pair):
                ys[m].append(r)
                log[m].update(runs=1, paid=r, wins=r > 0, draw_checks=count)
            for k, cap in enumerate((20, 12, 24)):
                n = min(cap, *(len(x[0][k]) for x in pair))
                for m, (views, r, _) in enumerate(pair):
                    rng = np.random.default_rng([h, s, k, 103])
                    for i in rng.choice(len(views[k]), n, replace=False):
                        x, bias = views[k][i]
                        items[m].append(
                            {"route": k, "role": h, "raw": x, "bias": bias, "pay": r}
                        )
                        log[m][ROUTES[k]] += 1
        for m in range(2):
            for k in range(3):
                group = [u for u in items[m] if (u["role"], u["route"]) == (h, k)]
                # Leave out the run whose log probability is being optimized.
                for u in group:
                    u["adv"] = u["pay"] - (sum(ys[m]) - u["pay"]) / (len(ys[m]) - 1)
                    u["weight"] = 0.5 / len(group)
                rms = mean(u["adv"] ** 2 for u in group) ** 0.5
                for u in group:
                    u["adv"] /= max(rms, 1e-6)
    print(log, flush=True)
    return list(zip(items, log, strict=True))


def batches(model, items):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from loom_batches import collate

    parts = []
    for k in range(3):
        view = sorted(
            (r for r in items if r["route"] == k), key=lambda r: r["raw"]["n_tok"]
        )
        for start in range(0, len(view), 36):
            pack = view[start : start + 36]
            e = encode(model, [r["raw"] for r in pack], list(range(len(pack))))
            a = b = 0
            rows = []
            for row, n, c in zip(pack, e["tokens"], e["n"], strict=True):
                x = row["raw"]
                rows.append(
                    {
                        "x": e["x"][a : a + n],
                        "at": e["pos"][b : b + c],
                        "kind": e["kind"][b : b + c],
                        "route": k,
                        "action": x["a"],
                        "state": 0,
                        "temp": 1.5 if k == 0 else 1.0,
                        "weight": row["weight"],
                        "adv": row["adv"],
                        "z": x["logits"].copy(),
                        "pair": None,
                    }
                )
                a += n
                b += c
            batch = collate(rows, None)
            batch["offset"] = pad_sequence(
                [torch.from_numpy(r["bias"]) for r in pack], batch_first=True
            )
            parts.append(batch)
    return parts


def corrected(z, b):
    # loom_net.forward has already divided raw logits by sampling temperature.
    return (z + b["offset"] / b["temp"][:, None]).masked_fill(~b["legal"], -1e7)


def step(net, data, train, project=corrected):
    import torch

    from loom_net import clipped, forward

    metrics = np.zeros((3, 3))
    err = 0.0
    with torch.set_grad_enabled(train):
        for b in data:
            k = b["route"]
            z = project(forward(net, b)[0], b)
            old = b["old"]
            p = z.log_softmax(1)
            err = max(err, (p - old).detach().abs().max().item())
            kl = (old.exp() * (old - p)).sum(1)
            gain = clipped(p, old, b["action"], b["adv"])
            entropy = -(p.exp() * p).sum(1)
            stat = torch.stack([gain, kl, entropy]) @ b["weight"]
            if train:
                (MASS[k] * (PENALTY[k] * stat[1] - stat[0])).backward()
            metrics[k] += stat.detach().numpy()
    if not np.isfinite(metrics).all():
        raise ValueError("non-finite update")
    return {"values": metrics.tolist(), "max_log_error": err}


def fit(lam, items, log):
    import torch

    from loom_net import groups

    net = parent()
    data = batches(net, items)
    params = groups(net)
    opt = torch.optim.Adam([{"params": v, "lr": RATES[k]} for k, v in params.items()])
    hist = []
    for j in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        row = step(net, data, j < STEPS)
        print(lam, j, row, flush=True)
        if j == 0 and row["max_log_error"] > 0.003:
            raise ValueError("different old log probabilities")
        if any(x[1] > LIMIT[k] for k, x in zip(ROUTES, row["values"], strict=True)):
            raise ValueError("outside KL budget")
        hist.append(row)
        if j < STEPS:
            opt.step()
    out = ROOT / ARMS[lam]
    out.mkdir(exist_ok=True)
    files = actor_files(out)
    for i, f in enumerate(files):
        net.export(f, i == 1, ARMS[lam], draft=i == 2)
    torch.save({"model": net.state_dict()}, out / "joint.pt")
    write(
        out / "summary.json",
        {
            "actors": list(map(digest, files)),
            "start": digest(START),
            "model": digest(PACKAGE),
            "source": digest(Path(__file__)),
            "inputs": config("parent", lam, True),
            "data": log,
            "history": hist,
        },
    )


if __name__ == "__main__":
    import torch

    torch.set_num_threads(4)
    for i, args in enumerate(prepare()):
        fit(i, *args)
