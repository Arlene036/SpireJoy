"""Train a real attention head against directed deck-to-offer relations."""

import argparse
from pathlib import Path

from g4_collect import signature
from g4_data import load, suffixes, targets
from joy16_rewards import PACKAGE
from kg_fit import LIMIT, RATES, ROUTES, START, STEPS, actor_files, parent, step
from kg_run import GRAPH, ROOT, config, digest, write

ARMS = ("edgeplain", "edgelink", "edgefake", "edgewin")
RANK = 0.05
INNER = 10
RATE = 0.0018


def gap(w, u, fake=False):
    import torch.nn.functional as F

    i = 3 if fake else 1
    return (F.linear(u[:, 0], w[0]) * F.linear(u[:, i] - u[:, i + 1], w[1])).sum(
        -1
    ) / w.shape[1] ** 0.5


def weights(block):
    import torch

    d = block.qkv.in_features
    return (
        block.qkv.weight.reshape(3, block.heads, d // block.heads, d)[:2, 0]
        .detach()
        .clone()
        .requires_grad_(torch.is_grad_enabled())
    )


def auxiliary(net, x, fake):
    import torch
    from torch.nn.functional import softplus

    block = net.build_last
    with torch.no_grad():
        u = block.n1(x)
    w = weights(block)
    opt = torch.optim.Adam([w], lr=RATE)
    for _ in range(INNER):
        opt.zero_grad(set_to_none=True)
        softplus(-gap(w, u, fake)).mean().backward()
        opt.step()
    return w.detach()


def order(net, parts, train):
    import torch
    from torch.nn.functional import softplus

    from loom_net import forward

    total = 0.0
    with torch.set_grad_enabled(train):
        for b in parts:
            if b["pref"] is None:
                continue
            z = forward(net, b)[0]
            loss = (b["pref"] * softplus(z[:, None, :] - z[:, :, None])).sum()
            if train:
                (RANK * loss).backward()
            total += float(loss.detach())
    return total


def diagnostics(net, x):
    import torch

    with torch.no_grad():
        block = net.build_last
        w = weights(block)
        u = block.n1(x)
        return {
            key: float((gap(w, u, i) > 0).float().mean())
            for i, key in enumerate(["edge", "placebo"])
        }


def safe(metrics):
    return all(x[1] <= LIMIT[k] for k, x in zip(ROUTES, metrics["values"], strict=True))


def install(net, w):
    import torch

    with torch.no_grad():
        b = net.build_last
        b.qkv.weight.view(3, b.heads, *w.shape[1:])[:2, 0].copy_(w)


def fit(label, parts, edges, pay, logs, labels):
    import torch

    from loom_net import groups

    targets(parts, pay, labels, int(label != "edgewin"))
    net = parent()
    params = groups(net)
    opt = torch.optim.Adam([{"params": v, "lr": RATES[k]} for k, v in params.items()])
    x, _ = edges
    history = []
    mix = 0.0
    for j in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        row = step(net, parts, j < STEPS)
        if j == 0 and row["max_log_error"] > 0.003:
            raise ValueError("behavior mismatch")
        if not safe(row):
            raise ValueError((label, "KL cap", row))
        row.update(order=order(net, parts, j < STEPS), mix=mix, **diagnostics(net, x))
        print(label, j, row, flush=True)
        history.append(row)
        if j == STEPS:
            break
        opt.step()
        if label in ("edgelink", "edgefake"):
            start = weights(net.build_last).detach()
            end = auxiliary(net, x, label == "edgefake")
            # Backtrack only against on-policy training KL. Combat has disjoint parameters.
            for mix in (1.0, 0.5, 0.25, 0.125, 0.0):
                install(net, start.lerp(end, mix))
                if safe(step(net, [b for b in parts if b["route"] != 2], False)):
                    break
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
            "source": [digest(Path(f)) for f in (__file__, "g4_data.py")],
            "inputs": config("parent", 0, True),
            "graph": digest(GRAPH),
            "collection": signature(),
            "data": logs,
            "n_edges": len(x),
            "history": history,
        },
    )


def main(arms):
    import torch

    torch.set_num_threads(4)
    parts, edges, pay, logs = load(parent())
    labels = suffixes(logs)
    print(logs, len(edges[1]), flush=True)
    for arm in arms:
        fit(arm, parts, edges, pay, logs, labels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arms", nargs="*")
    main(cli.parse_args().arms or ARMS)
