"""Reproduce the first batch's draft gradients independently of continued training.

Keep frozen option representations and rollout probabilities in a local cache only.
The full PPO execution still uses the simulator and the two trainable towers.
"""

import json
from pathlib import Path

from g7_probe import network
from g15_model import prepare, project
from g21_batches import data
from g21_collect import BASE, OUT, ROOT, digest, pin
from g21_data import receipt, validate
from g21_fit import ranks, readstate
from g21_fit import validate as check_model

CACHE = OUT / "head"
LABELS = {"w1": 0, "first": 2}


def capture(net, b):
    """Capture the actual post-SiLU inputs to the scalar draft projection."""
    from loom_net import forward

    seen = []
    handle = net.draft_out.register_forward_pre_hook(
        lambda _m, args: seen.append(args[0].detach())
    )
    try:
        output = forward(net, b)[0]
    finally:
        handle.remove()
    if len(seen) != 1:
        raise ValueError("unexpected activation count")
    return output, seen[0]


def readout(batch, weight, *, greedy=False):
    import torch.nn.functional as F

    def score(v):
        x = F.linear(v, weight, batch["intercept"]).squeeze(-1) / batch["temp"][:, None]
        return x.masked_fill(~batch["legal"], -1e7)

    raw = score(batch["base_x"])
    return raw, project(score(batch["graph_x"]), raw, batch, greedy=greedy)


def freeze(net, b, routed):
    import torch

    raw, x = capture(net, b)
    guided, y = capture(net, routed)
    result = {
        k: routed[k] for k in ("mapped", "graph", "legal", "temp", "mixer", "lambda")
    }
    result.update(base_x=x, graph_x=y, intercept=net.draft_out.bias.detach())
    before, after = readout(result, net.draft_out.weight)
    torch.testing.assert_close(raw, before)
    torch.testing.assert_close(after, project(guided, raw, routed))
    return result


def prepare_route(net, state, config):
    def route(b):
        return prepare(
            net,
            b,
            state["adapter"],
            state["gate"],
            config["scale"],
            state["edge"],
            config["gain"],
            state["mixer"],
            config["lambda"],
        )

    return route


def spec(k):
    check_model("g21_" + k)
    validate("start")
    return {
        "code": digest(Path(__file__)),
        "actor": digest(ROOT / BASE / "summary.json"),
        "training": digest(receipt("start")),
        "reference": digest(Path(f"results/graph21-{k}.json")),
        "column": LABELS[k],
    }


def load(k):
    import torch

    path = CACHE / f"{k}.pt"
    expected = {**spec(k), "values": digest(path)}
    if expected != json.loads(path.with_suffix(".json").read_text()):
        raise ValueError("readout cache drift")
    return torch.load(path, weights_only=True, map_location="cpu")


def cache(k):
    import torch

    from g8_fit import explore
    from loom_net import clipped

    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / f"{k}.pt"
    if path.with_suffix(".json").exists():
        load(k)
        return
    info = spec(k)
    net = network(BASE)[0]
    state = readstate(BASE)
    config = json.loads((ROOT / BASE / "relation.json").read_text())
    receipt_data = json.loads(Path(f"results/graph21-{k}.json").read_text())
    route = prepare_route(net, state, config)
    print(k, "checking batches", flush=True)
    natural, suffix, streams, count = data(net, "start", LABELS[k])
    if receipt_data["observations"] != count:
        raise ValueError("rollout mismatch")
    fork, active = ranks(net, natural, route, streams, LABELS[k])
    if active != receipt_data["informative"]:
        raise ValueError("missing ranking observations")
    print(k, "materializing draft features", flush=True)
    packed = []
    score = torch.zeros(3, dtype=torch.float64)
    err = 0.0
    with torch.no_grad():
        for stage, source in (("natural", fork), ("suffix", suffix)):
            for b in source:
                if b["route"]:
                    continue
                v = freeze(net, b, route(b))
                v.update({q: b[q] for q in ("action", "weight", "old", "adv")})
                v.update(route=0, stage=stage)
                if "rank_weight" in b:
                    v["rank_weight"] = b["rank_weight"]
                raw, z = readout(v, net.draft_out.weight)
                v.update(raw=raw, full=z)
                p = explore(z, v).log_softmax(1)
                old = v["old"]
                err = max(err, (p - old).abs().max().item())
                terms = [
                    clipped(p, old, b["action"], b["adv"]),
                    (old.exp() * (old - p)).sum(1),
                    -(p.exp() * p).sum(1),
                ]
                score += (torch.stack(terms) @ v["weight"]).double()
                packed.append(v)
    expected = receipt_data["steps"][0]["values"][0]
    torch.testing.assert_close(
        score, torch.tensor(expected, dtype=score.dtype), rtol=0.0001, atol=3e-6
    )
    if err > 0.003:
        raise ValueError("sampling drift")
    tmp = path.with_suffix(".tmp")
    torch.save(packed, tmp)
    tmp.replace(path)
    pin(path.with_suffix(".json"), {**info, "values": digest(path)})
    print(k, "verified", len(packed), score.tolist(), err, flush=True)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    for name in LABELS:
        cache(name)
