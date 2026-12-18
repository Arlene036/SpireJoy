"""Disentangle the learned tower, relation parameters, gain and deck sensitivity."""

import json
from pathlib import Path

import numpy as np

from g4_probe import movement, response
from g5_probe import shifted
from g6_panel import ARMS, policy
from g6_run import OUT, predict, spec, tokens
from kg_fit import parent
from kg_monitor import instruments, top
from kg_panel import fixed
from kg_run import ROLES, ROOT, digest, inputs, prior, weights, write

PROBE = Path("results/graph6-probe.json")


def complete(rows, indices, pairs, k):
    # Reproduce the exact matched controls from kg_monitor, retaining chronology.
    extended = list(rows) + [None] * sum(map(len, pairs.values()))
    for h in ROLES:
        for i, b, a, t in pairs[h]:
            _, s, f, r, deck, _ = rows[i]
            choices = []
            for j in indices[h]:
                _, other, f2, u, d2, _ = rows[j]
                if s == other or r["act"] != u["act"] or abs(len(deck) - len(d2)) > 2:
                    continue
                q = prior(d2, r["opts"], inputs())
                if top(q) >= 0 and top(q) != a:
                    choices.append((abs(len(deck) - len(d2)), abs(f - f2), j))
            j = min(choices)[2]
            _, s2, f2, _, d2, _ = rows[j]
            expected = prior(d2, r["opts"], inputs())
            if not np.array_equal(expected, k[b]) or t != top(expected):
                raise ValueError("unmatched synthetic context")
            extended[b] = (h, s2, f2, r, d2, expected)
    return extended


def relation(rows, model):
    return np.stack(
        [
            predict(tokens(d, r["opts"], r["act"], model), model)
            for _, _, _, r, d, _ in rows
        ]
    )


def conditional(z, pairs):
    a, b, u, v = np.array(pairs).T
    row = np.arange(len(a))
    gap = z[a, u] - z[a, v] - z[b, u] + z[b, v]
    best = z.argmax(1)
    return {
        "n": len(row),
        "positive": int((gap > 0).sum()),
        "matched_both": int(((best[a] == u) & (best[b] == v)).sum()),
        "mean_gap": float(gap.mean()),
    }


def compare(outs, indices, pairs, k, teacher):
    out = {}
    for h, ix in indices.items():
        out[h] = {}
        for name, z in outs.items():
            out[h][name] = {
                "context": conditional(z, pairs[h]),
                "relative": response(z - outs["plain"], k, pairs[h]),
                "off": movement(outs["internal"][ix], z[ix], teacher[ix]),
                "plain": movement(outs["plain"][ix], z[ix], teacher[ix]),
                "initial": movement(outs["initial"][ix], z[ix], teacher[ix]),
                "light_off": movement(outs["light_off"][ix], z[ix], teacher[ix]),
            }
    return out


def run():
    import torch

    fn, indices, pairs, k, raw = instruments()
    rows = list(fixed())
    n = len(rows)
    net = parent()
    if abs(fn(net)[:n] - raw[:n]).max() > 0.003:
        raise ValueError("wrong reference")
    all_rows = complete(rows, indices, pairs, k)
    result = {}
    for label in dict.fromkeys(ARMS.values()):
        model = torch.load(
            ROOT / label / "joint.pt", weights_only=True, map_location="cpu"
        )
        net.load_state_dict(model["model"])
        for i, f in enumerate(weights(label)):
            p = OUT / f"verify-{i}.e2ew"
            net.export(p, i == 1, label, draft=i == 2)
            if digest(p) != digest(f):
                raise ValueError("drift")
            p.unlink()
        if (
            "relation" in model
            and model["relation"].tolist()
            != json.loads((ROOT / label / "relation.json").read_text())["weights"]
        ):
            raise ValueError("head drift")
        result[label] = fn(net)
    plain = result["edgeplain"]
    internal = result["rel6strong"]
    d = relation(all_rows, policy("strong"))
    init = relation(all_rows, spec("strong"))
    live = shifted(internal, d)
    outputs = {
        "w": result["edgewin"],
        "plain": plain,
        "internal": internal,
        "light_off": result["rel6light"],
        "light": shifted(result["rel6light"], relation(all_rows, policy("light"))),
        "initial": shifted(internal, init),
        "strong": live,
        "half": shifted(internal, d * 0.5),
        "extra": shifted(internal, d * 1.5),
        "inference": shifted(plain, init),
        "rotate": shifted(result["rel6false"], relation(all_rows, policy("rotate"))),
        "rotate_off": result["rel6false"],
    }
    direction = {}
    for j, key in enumerate(["forward", "reverse"]):
        model = policy("strong")
        model["weights"][1 - j][1] = [0.0] * 4
        direction[key] = relation(all_rows, model)
        outputs[key] = shifted(internal, direction[key])
    if not np.allclose(
        direction["forward"] + direction["reverse"], d, atol=2e-6, rtol=0
    ):
        raise ValueError("sum")
    stats = compare(outputs, indices, pairs, k, init)
    write(PROBE, stats)
    np.savez(
        OUT / "fixed.npz",
        **{label: z[:n] for label, z in outputs.items()},
        delta=d[:n],
        fwd=direction["forward"][:n],
        rev=direction["reverse"][:n],
    )
    for h in ROLES:
        for name in outputs:
            p = stats[h][name]
            print(
                h,
                name,
                p["plain"]["changed"],
                p["off"]["changed"],
                p["context"]["positive"],
                p["context"]["matched_both"],
            )


if __name__ == "__main__":
    run()
