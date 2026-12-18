"""Fit edge messages before shared block three and monitor actual choices."""

from pathlib import Path

from g4_fit import order, safe
from g7_probe import network
from g8_fit import GATE_RATE, RATE, STEPS, explore
from g9_collect import HIGH, OUT, ROOT, digest, write
from g9_data import expand, training_data
from g10_edges import adapt, training
from g10_run import ARMS, GAIN
from kg_fit import RATES, actor_files, step


def monitor(net, draft, prepare):
    import torch

    from loom_net import forward

    totals = {
        "menus": 0,
        "linked": 0,
        "changed": 0,
        "early_only": 0,
        "high": 0,
        "high_changed": 0,
        "reversed_wiring": 0,
        "tv_sum": 0.0,
    }
    with torch.no_grad():
        for b in draft:
            z, late, off, rev = [
                forward(net, t)[0]
                for t in (prepare(b), prepare(b, cut=True), b, prepare(b, reverse=True))
            ]
            a = z.argmax(1)
            diff = a != off.argmax(1)
            high = (off.topk(2).values.diff(dim=1).squeeze(1) * -1.5 >= 3) & (
                b["legal"].sum(1) > 1
            )
            totals["menus"] += len(a)
            totals["linked"] += int(b["adjacent"].any(1).any(1).sum())
            totals["changed"] += int(diff.sum())
            totals["early_only"] += int((a != late.argmax(1)).sum())
            totals["high"] += int(high.sum())
            totals["high_changed"] += int((high & diff).sum())
            totals["reversed_wiring"] += int((a != rev.argmax(1)).sum())
            totals["tv_sum"] += float(
                (explore(z, b).exp() - explore(off, b).exp()).abs().sum() / 2
            )
    totals["tv"] = totals.pop("tv_sum") / totals["menus"]
    return totals


def fit(key, natural, save=True):
    import torch

    from loom_net import groups

    label = ARMS[key]
    col = int(key != "binary")
    increment = 1.0
    gain = GAIN[key]
    edge = torch.nn.Parameter(torch.zeros(4, 256))
    parts = training_data(natural, None, col)
    net, v = network(HIGH)
    w = torch.nn.Parameter(v.clone())
    gate = torch.nn.Parameter(torch.zeros(20))
    opt = torch.optim.Adam(
        [{"params": p, "lr": RATES[k]} for k, p in groups(net).items()]
        + [
            {"params": [edge], "lr": 0.002},
            {"params": [w], "lr": RATE},
            {"params": [gate], "lr": GATE_RATE},
        ]
    )
    params = [p for group in opt.param_groups for p in group["params"]]
    draft = [b for b in natural[0] if not b["route"]]

    history = []
    fraction = 1.0
    scale = 4.0

    def route(b, *, cut=False, reverse=False, trial=None):
        return adapt(
            net,
            b,
            w,
            gate,
            scale if trial is None else trial,
            edge,
            0.0 if cut else gain,
            reverse,
        )

    for j in range(STEPS + 1):
        train = j < STEPS
        opt.zero_grad(set_to_none=True)
        row = step(net, (route(b) for b in parts), train, explore)
        if not safe(row) or (j == 0 and row["max_log_error"] > 0.003):
            raise ValueError("policy drift")
        if train:
            row.update(ppo_grad=float(w.grad.norm()), gate_grad=float(gate.grad.norm()))
            row["edge_ppo_grad"] = float(edge.grad.norm())
        usage = monitor(net, draft, route)
        row.update(
            scale=scale,
            fraction=fraction,
            usage=usage,
            ranking=order(net, (route(b) for b in parts if not b["route"]), train),
        )
        history.append(row)
        print(j, scale, fraction, usage, row["values"][0][1], flush=True)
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
                        (route(b, trial=proposal) for b in parts),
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
        {
            "edge": edge.detach(),
            "model": net.state_dict(),
            "adapter": w.detach(),
            "gate": gate.detach(),
        },
        base / "joint.pt",
    )
    write(
        base / "relation.json",
        {
            "rotate": False,
            "gain": gain,
            "edge": edge.detach().tolist(),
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
            "gain": gain,
            "history": history,
            "key": key,
            "increment": increment,
            "payment": "JoyRM16" if col else "W",
            "start": digest(ROOT / HIGH / "joint.pt"),
            "sources": {
                p: digest(Path(p))
                for p in (
                    "g10_fit.py",
                    "g10_edges.py",
                    "g10_run.py",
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
    net = network(HIGH)[0]
    data = expand(net)
    training(net, data)
    for key in ("early", "strong", "binary"):
        print(key, flush=True)
        fit(key, data)
