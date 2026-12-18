"""Paired PPO with an expanded all-action ranking panel and optional suffix credit."""

import sys
from pathlib import Path

from g4_fit import order, safe
from g7_probe import network
from g8_fit import GATE_RATE, RATE, STEPS, apply, explore, monitor
from g9_collect import HIGH, OUT, ROOT, digest, write
from g9_data import continuation, expand, training_data
from g9_run import ARMS
from kg_fit import RATES, actor_files, step


def fit(key, natural, extra=None, save=True):
    import torch

    from loom_net import groups

    label = ARMS[key]
    col = int(key not in ("win", "postwin"))
    if (key in ("postwin", "balanced", "strong")) != (extra is not None):
        raise ValueError("wrong suffix credit")
    increment = 3.0 if key == "strong" else 1.0
    parts = training_data(natural, extra, col)
    net, v = network(HIGH)
    w = torch.nn.Parameter(v.clone())
    gate = torch.nn.Parameter(torch.zeros(20))
    opt = torch.optim.Adam(
        [{"params": p, "lr": RATES[k]} for k, p in groups(net).items()]
        + [{"params": [w], "lr": RATE}, {"params": [gate], "lr": GATE_RATE}]
    )
    params = [p for group in opt.param_groups for p in group["params"]]
    draft = [b for b in natural[0] if not b["route"]]
    tail = [] if extra is None else [b for b in extra[0] if not b["route"]]
    history = []
    fraction = 1.0
    scale = 4.0
    for j in range(STEPS + 1):
        train = j < STEPS
        opt.zero_grad(set_to_none=True)
        row = step(net, [apply(b, w, gate, scale) for b in parts], train, explore)
        if not safe(row) or (j == 0 and row["max_log_error"] > 0.003):
            raise ValueError("policy drift")
        if train:
            row.update(ppo_grad=float(w.grad.norm()), gate_grad=float(gate.grad.norm()))
        usage = monitor(net, draft, w.detach() * (scale / 4.0), gate)
        usage["gain_p10_50_90"] = [s * scale / 4 for s in usage["gain_p10_50_90"]]
        if tail:
            t = monitor(net, tail, w.detach() * (scale / 4.0), gate)
            t["gain_p10_50_90"] = [s * scale / 4 for s in t["gain_p10_50_90"]]
            row["suffix_usage"] = t
        row.update(
            scale=scale,
            fraction=fraction,
            usage=usage,
            ranking=order(
                net, [apply(b, w, gate, scale) for b in parts if not b["route"]], train
            ),
        )
        history.append(row)
        print(j, scale, fraction, usage["changes"], row["values"][0][1], flush=True)
        if not train:
            break
        # Backtrack the joint proposal, including the scheduled increment.
        before = [p.detach().clone() for p in params]
        opt.step()
        with torch.no_grad():
            after = [p.detach().clone() for p in params]
            for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.0):
                proposal = scale + fraction * increment
                for p, a, c in zip(params, before, after, strict=True):
                    p.copy_(a.lerp(c, fraction))
                if safe(
                    step(
                        net,
                        [apply(b, w, gate, proposal) for b in parts],
                        False,
                        explore,
                    )
                ):
                    scale = proposal
                    break
    if not save:
        return history
    base = ROOT / label
    base.mkdir(exist_ok=True)
    files = actor_files(base)
    for i, f in enumerate(files):
        net.export(f, i == 1, label, draft=i == 2)
    torch.save(
        {"model": net.state_dict(), "adapter": w.detach(), "gate": gate.detach()},
        base / "joint.pt",
    )
    write(
        base / "relation.json",
        {
            "rotate": False,
            "projection": w.detach().tolist(),
            "scale": scale,
            "gate": gate.detach().tolist(),
        },
    )
    write(
        base / "summary.json",
        {
            "actors": list(map(digest, files)),
            "relation": digest(base / "relation.json"),
            "sample": digest(OUT / "lock.json"),
            "data": natural[-1],
            "tail": extra[-1] if extra else None,
            "history": history,
            "key": key,
            "increment": increment,
            "payment": "JoyRM16" if col else "W",
            "start": digest(ROOT / HIGH / "joint.pt"),
            "sources": {
                p: digest(Path(p))
                for p in (
                    "g9_fit.py",
                    "g9_data.py",
                    "g9_collect.py",
                    "g9_tail.py",
                    "g8_fit.py",
                    "g8_data.py",
                    "g7_fit.py",
                    "kg_fit.py",
                    "g4_fit.py",
                )
            },
        },
    )


if __name__ == "__main__":
    import torch

    torch.set_num_threads(3)
    wait = "--follow" in sys.argv
    net = network(HIGH)[0]
    data = expand(net, wait=wait)
    for key in ("win", "wide"):
        fit(key, data)
    extra = continuation(net, wait=wait)
    for key in ("postwin", "balanced", "strong"):
        fit(key, data, extra)
