"""Measure optimizer conflict, separately from graph disagreement. No optimizer step."""

import json
from pathlib import Path

import numpy as np

from g7_probe import network
from g15_fit import explore, rank, step
from g15_model import predict, prepare, project
from g19_fit import slope
from g21_collect import BASE, digest, write
from g21_fit import readstate
from g23_interference import geometry
from g24_batches import COLUMNS, data, ranks
from g24_fit import MODELS, OUT, validate


def analyze():
    import torch

    from loom_net import forward

    cfg = validate("guide")
    receipt = Path("results/graph24-guide.json")
    fit = json.loads(receipt.read_text())
    gradfile = OUT / "guide/guide.grad"
    if digest(gradfile) != fit["grad"]:
        raise ValueError("wrong initial update")
    start = torch.load(gradfile, weights_only=True, map_location="cpu")
    net = network(BASE)[0]
    s = readstate(BASE)
    natural, suffix, streams, _ = data(net, "guide", None)

    def route(b):
        return prepare(
            net,
            b,
            s["adapter"],
            s["gate"],
            cfg["scale"],
            s["edge"],
            cfg["gain"],
            s["mixer"],
            cfg["lambda"],
        )

    def sampler(z, b):
        if "mixer" in b:
            z = project(z, forward(net, b["plain"])[0], b)
        return explore(z, b)

    fork, info = ranks(net, natural, route, streams, COLUMNS["guide"])
    if info != fit["comparisons"]:
        raise ValueError("ranking panel drift")
    root = [b for b in fork if not b.get("nested24")]
    follow = [b for b in fork if b.get("nested24")]

    def flatten():
        return {
            k: v.grad.detach().clone() if v.grad is not None else torch.zeros_like(v)
            for k, v in net.named_parameters()
            if k in start
        }

    def compare(a, b, keys):
        def vec(g):
            return torch.cat([g[k].ravel() for k in keys]).double().numpy()

        x, y = geometry(vec(a), vec(b)), {}
        y.update(cosine=x["cosine"], left_norm=x["rank_norm"], right_norm=x["ppo_norm"])
        return y

    def at(index):
        net.zero_grad(set_to_none=True)
        ppo = step(net, (route(b) for b in (*natural, *suffix)), True, sampler)
        p = flatten()
        net.zero_grad(set_to_none=True)
        a = rank(net, root, route, True)
        r = flatten()
        net.zero_grad(set_to_none=True)
        b = rank(net, follow, route, True)
        f = flatten()
        both = {k: r[k] + f[k] for k in p}
        if index == 0:
            for k, v in start.items():
                torch.testing.assert_close(p[k] + both[k], v, rtol=2e-5, atol=3e-6)
        log = fit["steps"][index]
        np.testing.assert_allclose(ppo["values"], log["values"], atol=2e-6)
        np.testing.assert_allclose(a + b, log["rank"], atol=2e-6)
        out = {"root_loss": 2 * a, "follow_loss": 2 * b, "total_rank": a + b}
        for group, keys in (
            ("head", ["draft_out.weight"]),
            (
                "shared_build",
                [
                    k
                    for k in both
                    if k != "draft_out.weight"
                    and (r[k].count_nonzero() or f[k].count_nonzero())
                ],
            ),
        ):
            out[group] = {
                "rank_ppo": compare(both, p, keys),
                "root_follow": compare(r, f, keys),
                "root_ppo": compare(r, p, keys),
                "follow_ppo": compare(f, p, keys),
            }
        return out

    def at_scale(factor):
        with torch.no_grad():
            net.draft_out.weight.mul_(factor)
            result = {"slope": slope(net, root)}
            for name, rows in (("root", root), ("follow", follow)):
                result[name + "_loss"] = 2 * rank(net, rows, route, False)
                ids = []
                for b in rows:
                    raw = forward(net, b)[0]
                    pred = predict(net, route(b), raw, greedy=True)
                    for key, a in zip(b["ids"], pred.argmax(1).tolist(), strict=True):
                        if key in streams[1 if name == "root" else 2]:
                            ids.append(a)
                result[name] = np.array(ids)
        return result

    result = {"control": digest(receipt), "initial": at(0)}
    factor = fit["steps"][-2]["projection"]["factor"]
    checks = {"start": at_scale(1.0), "start_scaled": at_scale(1 / factor)}
    net.load_state_dict(readstate(MODELS["guide"])["model"])
    result["final"] = at(-1)
    checks.update(accepted=at_scale(1.0), proposal=at_scale(1 / factor))
    np.testing.assert_allclose(
        checks["proposal"]["slope"],
        fit["steps"][-2]["projection"]["proposal"],
        rtol=2e-6,
    )
    for group in checks.values():
        for k in ("root", "follow"):
            if len(group[k]) != info[k]["menus"]:
                raise ValueError("incomplete ranking set")
            for target in ("start", "accepted"):
                group[k + "_vs_" + target] = int(np.sum(group[k] != checks[target][k]))
    for group in checks.values():
        del group["root"], group["follow"]
    write(Path("results/graph24-projection.json"), checks)
    return result


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    write(Path("results/graph24-conflict.json"), analyze())
