"""Read-only measurements during exact replay of PPO. Never optimize these metrics."""

import json
from collections import Counter, defaultdict

import numpy as np

from kg_fit import ARMS, RATES, STEPS, batches, parent, prepare, step
from kg_panel import fixed
from kg_rank import rank
from kg_run import ROLES, ROOT, TRAIN, check, inputs, inspect, prior, read, write
from prism_cache import draw, stream
from relay_context import transplant


def probabilities(z):
    x = np.exp(z - z.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def exposure(scales=(0, 1)):
    """Hold the current menu, pre-intervention logits and actual sampling RNG fixed."""
    result = {}
    for lam in scales:
        src = check("parent", lam, True)
        for h in ROLES:
            a = Counter()
            for s in TRAIN:
                (g,) = read(src / f"{h}-{s}.gz")
                inspect(g, lam, True)
                rng = stream(s ^ (0x9ABA60F if h == "Silent" else 0x1EDC344))
                ticks = [next(rng) for _ in range(g["end"])]
                for p, (i, deck, k, z) in zip(g["picks"], g["kg"], strict=True):
                    if len(z) < 2:
                        continue
                    values = np.asarray(k, dtype="f")
                    z = np.asarray(z, dtype="f")
                    scores = [(z + t * values) / 1.5 for t in [0, max(1, lam)]]
                    if lam == 3:
                        scores[1] = rank(z, lam * values, p[2], True)
                        if p[2][-1][0] == 18 and not np.isclose(
                            probabilities(scores[0])[-1],
                            probabilities(scores[1])[-1],
                            atol=1e-6,
                        ):
                            raise ValueError("changed skip mass")
                    aa = [draw(x, ticks[i]) for x in scores]
                    if aa[int(lam > 0)] != p[3]:
                        raise ValueError("sample drift")
                    prob = [probabilities(x) for x in scores]
                    a.update(
                        menus=1,
                        coverage=max(k) > 0,
                        heterogeneous=int(np.ptp(values) > 0),
                        changed=aa[0] != aa[1],
                        argmax=int(np.argmax(scores[0]) != np.argmax(scores[1])),
                        tv=float(abs(prob[1] - prob[0]).sum()) / 2,
                        changed_skip=p[2][aa[0]][0] == 18 and aa[0] != aa[1],
                        draw_without=float(values[aa[0]]),
                        draw_with=float(values[aa[1]]),
                    )
            result[(ARMS + ("strong", "ranked"))[lam] + "_" + h] = a
    return result


def top(k):
    a = np.argsort(k[:3])
    return int(a[-1]) if k[a[-1]] - k[a[-2]] >= 0.2 else -1


def contexts():
    rows = list(fixed())
    meta = []
    pairs = defaultdict(list)
    indices = defaultdict(list)
    for h, s, floor, r, deck, k in rows:
        indices[h].append(len(meta))
        meta.append((r, k))
    for i, (h, s, floor, r, deck, k) in enumerate(rows):
        a = top(k)
        if a < 0:
            continue
        options = []
        for j in indices[h]:
            _, o, f2, state, d2, _ = rows[j]
            if s == o or r["act"] != state["act"] or abs(len(deck) - len(d2)) > 2:
                continue
            other = prior(d2, r["opts"], inputs())
            if top(other) >= 0 and top(other) != a:
                options.append(
                    ((abs(len(deck) - len(d2)), abs(floor - f2), j), state, other)
                )
        if not options:
            continue
        _, state, q = min(options, key=lambda t: t[0])
        new = transplant(state, r)
        pairs[h].append((i, len(meta), a, top(q)))
        meta.append((new, q))
    return meta, indices, pairs


def evaluate(z, k, indices, pairs):
    results = {}
    for h, ix in indices.items():
        scores = z[ix]
        values = k[ix]
        # Evaluate alignment among cards separately from the skip decision.
        valid = np.ptp(values[:, :3], axis=1) > 0
        take = probabilities(scores[:, :3])
        action = scores.argmax(1)
        with_graph = (scores + values).argmax(1)
        preferred = values[:, :3].max(1)
        agree = (values[np.arange(len(ix)), action] == preferred) & (action < 3)

        def alignment(p, values=values, valid=valid):
            return float((p * values[:, :3]).sum(1)[valid].mean())

        r = {
            "menus": len(ix),
            "informative": int(valid.sum()),
            "K_cards": alignment(take),
            "K_with_graph": alignment(probabilities((scores + values)[:, :3])),
            "aligned": int(agree[valid].sum()),
            "skip": int((action == 3).sum()),
            "direct_switch": int((action != with_graph).sum()),
        }
        if pairs[h]:
            a, b, u, v = np.array(pairs[h]).T
            p = probabilities(z[:, :3])
            gap = (p[a, u] - p[a, v] - p[b, u] + p[b, v]) / 2
            pred = z.argmax(1)
            r.update(
                pairs=len(a),
                direction=float(gap.mean()),
                right_way=int((gap > 0).sum()),
                both_correct=int(((pred[a] == u) & (pred[b] == v)).sum()),
                switches=int((pred[a] != pred[b]).sum()),
            )
        results[h] = r
    return results


def instruments():
    import torch

    from loom_net import forward

    torch.set_num_threads(4)
    meta, indices, pairs = contexts()
    val = batches(
        parent(),
        [
            {"raw": r, "bias": np.zeros_like(k), "weight": 0.0, "adv": 0.0, "route": 0}
            for r, k in meta
        ],
    )
    # batches() sorts rows by token count. Undo this permutation for pairing.
    order = np.argsort(np.argsort([r["n_tok"] for r, _ in meta], kind="stable"))
    k = np.stack([a for _, a in meta])
    raw = np.stack([r["logits"] for r, _ in meta])

    def scores(net):
        with torch.no_grad():
            return np.concatenate([(forward(net, b)[0] * 1.5).numpy() for b in val])[
                order
            ]

    return scores, indices, pairs, k, raw


def replay():
    import torch

    from loom_net import groups

    scores, indices, pairs, k, raw = instruments()
    result = {"exposure": exposure(), "steps": {}}
    pred = {}
    for i, (data, counts) in enumerate(prepare()):
        name = ARMS[i]
        net = parent()
        train = batches(net, data)
        params = groups(net)
        opt = torch.optim.Adam(
            [{"params": v, "lr": RATES[key]} for key, v in params.items()]
        )
        info = json.loads((ROOT / name / "summary.json").read_text())
        if counts != info["data"]:
            raise ValueError("different samples")
        history = []
        for j in range(STEPS + 1):
            opt.zero_grad(set_to_none=True)
            z = scores(net)
            if j == 0 and not np.allclose(
                z[: len(raw) - sum(map(len, pairs.values()))],
                raw[: len(raw) - sum(map(len, pairs.values()))],
                atol=0.003,
                rtol=0,
            ):
                raise ValueError("wrong starting policy")
            history.append(evaluate(z, k, indices, pairs))
            print(name, j, history[-1], flush=True)
            stats = step(net, train, j < STEPS)
            if not np.allclose(
                stats["values"], info["history"][j]["values"], rtol=1e-6, atol=1e-7
            ):
                raise ValueError("training replay mismatch")
            if j < STEPS:
                opt.step()
        pred[name] = z
        saved = torch.load(
            ROOT / name / "joint.pt", weights_only=True, map_location="cpu"
        )["model"]
        if not all(torch.equal(x, saved[key]) for key, x in net.state_dict().items()):
            raise ValueError("training replay weights differ")
        result["steps"][name] = history
    result["change"] = {}
    for h, idx in indices.items():
        a, b = [pred[l][idx].argmax(1) for l in ARMS]
        gain = k[idx, b] - k[idx, a]
        result["change"][h] = {
            "different": int((a != b).sum()),
            "positive": int((gain > 1e-6).sum()),
            "negative": int((gain < -1e-6).sum()),
        }
    write(ROOT / "monitor.json", result)
    print("identical tensors", result["change"], flush=True)


if __name__ == "__main__":
    replay()
