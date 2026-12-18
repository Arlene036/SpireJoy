"""Joint on-policy PPO plus all-action continuation ranking. No action imitation."""

import json
from pathlib import Path

import numpy as np

from g4_fit import order, safe
from g7_fit import augment
from g7_probe import network
from g8_collect import ARMS, EPS, HIGH, OUT, PLAN, ROOT, digest, manifest, write
from g8_data import load, targets
from kg_fit import RATES, actor_files, step

STEPS = 4
RATE = 0.0016
GATE_RATE = 0.055


def factor(b, gate):
    x = b["graph"]
    avg = x.sum(1, keepdim=True) / b["legal"].sum(1)[:, None, None]
    return 1 + ((x @ gate[:10]) + ((x - avg) @ gate[10:])).tanh()


def apply(b, w, gate, scale=4.0):
    if b["route"]:
        return b
    return augment(b, w, scale * factor(b, gate).unsqueeze(-1))


def explore(z, b):
    if b["route"]:
        return z
    mask = b["legal"]
    prob = (1 - EPS) * z.softmax(1) + EPS / mask.sum(1, keepdim=True).to(z.dtype)
    return prob.log().masked_fill(~mask, -1e7)


def monitor(net, draft, w, gate):
    import torch

    from loom_net import forward

    with torch.no_grad():
        sums = np.zeros(6)
        gains = []
        for b in draft:
            ix = torch.arange(len(b["action"]))
            z = forward(net, apply(b, w, gate))[0]
            q = forward(net, b)[0]
            a, c = z.argmax(1), q.argmax(1)
            p, u = explore(z, b).exp(), explore(q, b).exp()
            v = (p - u).abs().sum(1) * 0.5
            mixed = b["kind"][ix, a] != b["kind"][ix, c]
            gains += (4 * factor(b, gate))[b["graph"].ne(0).any(-1)].tolist()
            sums += [
                len(a),
                int((a != c).sum()),
                int(mixed.sum()),
                float(v.sum()),
                float((z.softmax(1).max(1).values >= 0.995).sum()),
                int((b["kind"][ix, a] == 18).sum()),
            ]
    return {
        "menus": int(sums[0]),
        "changes": int(sums[1]),
        "cross_skip": int(sums[2]),
        "tv": sums[3] / sums[0],
        "greedy_skips": int(sums[5]),
        "saturated_at_draft_temp_before_mix": int(sums[4]),
        "gain_p10_50_90": np.quantile(gains, [0.1, 0.5, 0.9]).tolist(),
    }


def fit(key, parts, pay, pairs, logs, save=True):
    import torch

    from loom_net import groups

    targets(parts, pay, pairs, int(key != "win"))
    net, v = network(HIGH)
    if (
        v.tolist()
        != json.loads((ROOT / HIGH / "relation.json").read_text())["projection"]
    ):
        raise ValueError("stale initial head")
    w = torch.nn.Parameter(v.clone())
    gate = torch.nn.Parameter(torch.zeros(20), requires_grad=key == "gate")
    opt = torch.optim.Adam(
        [{"params": p, "lr": RATES[k]} for k, p in groups(net).items()]
        + [{"params": [w], "lr": RATE}, {"params": [gate], "lr": GATE_RATE}]
    )
    params = [p for group in opt.param_groups for p in group["params"]]
    history = []
    draft = [b for b in parts if not b["route"]]
    fraction = 1.0
    for j in range(STEPS + 1):
        train = j < STEPS
        opt.zero_grad(set_to_none=True)
        row = step(net, [apply(b, w, gate) for b in parts], train, explore)
        if not safe(row) or (j == 0 and row["max_log_error"] > 0.003):
            raise ValueError((key, "ratio check", row))
        if train:
            row["ppo_grad"] = float(w.grad.norm())
            if gate.requires_grad:
                row["gate_grad"] = float(gate.grad.norm())
        row.update(
            fraction=fraction,
            ranking=order(net, [apply(b, w, gate) for b in draft], train),
            usage=monitor(net, draft, w, gate),
        )
        history.append(row)
        print(
            key,
            j,
            round(row["ranking"], 4),
            [round(x[1], 6) for x in row["values"]],
            row["usage"],
            flush=True,
        )
        if train:
            before = [p.detach().clone() for p in params]
            opt.step()
            with torch.no_grad():
                after = [p.detach().clone() for p in params]
                for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.0):
                    if fraction < 1.0:
                        for p, a, c in zip(params, before, after, strict=True):
                            p.copy_(a.lerp(c, fraction))
                    if safe(
                        step(net, [apply(b, w, gate) for b in parts], False, explore)
                    ):
                        break
    if not save:
        return history
    label = ARMS[key]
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
            "scale": 4.0,
            "gate": gate.detach().tolist(),
        },
    )
    write(
        base / "summary.json",
        {
            "actors": list(map(digest, files)),
            "relation": digest(base / "relation.json"),
            "sample": manifest(),
            "data": logs,
            "history": history,
            "calibration": key == "gate",
            "payment": "wins" if key == "win" else "JoyRM16",
            "start": digest(ROOT / HIGH / "joint.pt"),
            "sources": {
                p: digest(Path(p))
                for p in [
                    "g8_fit.py",
                    "g8_data.py",
                    "g7_fit.py",
                    "kg_fit.py",
                    "g4_fit.py",
                ]
            },
        },
    )


def main():
    import sys

    import torch

    torch.set_num_threads(3)
    if "--smoke" in sys.argv:
        data = load(network(HIGH)[0], seeds=PLAN["train"][:4])
        fit("gate", *data, save=False)
        return
    data = load(network(HIGH)[0], wait="--follow" in sys.argv)
    write(OUT / "batch.json", data[-1])
    for key in ("gate", "win", "joy"):
        fit(key, *data)


if __name__ == "__main__":
    main()
