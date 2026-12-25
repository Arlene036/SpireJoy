"""Frozen auxiliary heads on unseen menus. Evaluate only observed two-boss pairs.

Primary endpoint is 'paid' per visible stream. For paired uncertainty, keep
both roles, both streams and all pairs from one opening in the same cluster.
"""

from pathlib import Path

import numpy as np

import g20_aux as aux
from g7_probe import network
from g18_fit import start
from g19_fit import prepare
from g20_fit import ARMS, ROOT, model, validated
from g20_run import ACTORS, HOLD, ROLES, relation, write


def prior():
    known = set()
    events = []
    for part in aux.TRAINING:
        for *_, links in aux.load(part):
            for _, x, y, *_, obs in links:
                known.add(frozenset((x, y)))
                events.extend(obs)
    return known, np.mean(events, axis=0)


def predict(k, batches):
    import torch

    path = ROOT / model(k)
    spec = validated(k)
    net, _ = network(model(k))
    parent = start("guide")[0] if k == "typed" else None
    control = network(ACTORS["standard"])[0] if k == "typed" else None
    weights = torch.load(path / "joint.pt", map_location="cpu", weights_only=True)
    head = aux.head()
    head.load_state_dict(
        torch.load(path / "decoder.pt", map_location="cpu", weights_only=True)
    )
    options = [k]
    if k == "typed":
        options.extend(
            (
                "off",
                "reverse",
                "before",
                "standardOff",
                "standard",
                "noEarly",
                "noLate",
                "quarterEarly",
            )
        )
        control_spec = relation("standard")
        control_weights = torch.load(
            ROOT / ACTORS["standard"] / "joint.pt",
            map_location="cpu",
            weights_only=True,
        )
    output = {}
    roles = {}
    with torch.no_grad():
        for name in options:
            ev = []
            role = []
            actor = {"before": parent, "standardOff": control, "standard": control}.get(
                name, net
            )
            config, state = (
                (control_spec, control_weights)
                if name == "standard"
                else (spec, weights)
            )
            for b, p, _ in batches:
                r = (
                    b
                    if name in ("off", "before", "standardOff")
                    else prepare(
                        actor,
                        b,
                        state["adapter"] * (0 if name == "noLate" else 1),
                        state["gate"],
                        config["scale"],
                        state["edge"],
                        config["gain"]
                        * {"noEarly": 0, "quarterEarly": 0.25}.get(name, 1),
                        state["mixer"],
                        config["lambda"],
                        reverse=name == "reverse",
                    )
                )
                z, v = head(*aux.features(actor, r, p))
                ev.append(z.double().sigmoid().numpy())
                if k == "typed":
                    role.append(v.argmax(-1).numpy())
            output[name] = np.vstack(ev)
            if role:
                roles[name] = np.vstack(role)
    return output, roles


def recalibrate(k, train, batches):
    """Diagnostic only. Refit a fresh readout on the frozen, final routed features.

    Use identical semantic labels and optimizer steps on both actors. Neither
    readout is visible to the policies or used to choose the saved checkpoint.
    """
    import torch

    spec = relation(k)
    actor = network(ACTORS[k])[0].requires_grad_(False)
    state = torch.load(
        ROOT / ACTORS[k] / "joint.pt", map_location="cpu", weights_only=True
    )

    def route(b):
        return prepare(
            actor,
            b,
            state["adapter"],
            state["gate"],
            spec["scale"],
            state["edge"],
            spec["gain"],
            state["mixer"],
            spec["lambda"],
        )

    train_routed = [(route(b), p, keys) for b, p, keys in train]
    head = aux.prefit(actor, train_routed)
    with torch.no_grad():
        values = [head(*aux.features(actor, route(b), p)) for b, p, _ in batches]
    return np.vstack([z.double().sigmoid().numpy() for z, _ in values]), np.vstack(
        [r.argmax(-1).numpy() for _, r in values]
    )


def losses(prob, y):
    """y averages 1 or 2 indicators. Average the losses over the indicators."""
    p = np.clip(prob, 1e-10, 1 - 1e-10)
    return p * p - 2 * p * y + y, -y * np.log(p) - (1 - y) * np.log1p(-p)


def interval(delta, cluster, weight, draws=4000):
    _, i = np.unique(cluster, return_inverse=True)
    numerator = np.bincount(i, weights=delta * weight)
    n = np.bincount(i, weights=weight)
    rng = np.random.default_rng(2018)
    b = rng.integers(0, len(n), size=(draws, len(n)))
    return [
        float(numerator.sum() / n.sum()),
        *np.quantile(numerator[b].sum(1) / n[b].sum(1), [0.025, 0.975]).tolist(),
    ]


def report(which, keys, pred, role, y, targets, w):
    s = np.array([r[1] for r in keys])
    mask = which & (w > 0)
    if not mask.any():
        return {"pairs": int(which.sum()), "streams": 0}
    m = w[mask]
    j = aux.TASKS.index("paid")
    n = len(keys)
    out = {
        "pairs": int(which.sum()),
        "streams": int(m.sum()),
        "clusters": len(set(s[mask])),
        "positives": np.rint(m @ y[mask]).astype(int).tolist(),
        "models": {},
        "typed_minus": {},
    }
    active = which[:, None] & (targets[:, :, -1] == 0)
    out["active_endpoints"] = int(active.sum())
    out["role_hits"] = {
        k: int(
            (
                (np.take_along_axis(targets, a[..., None], -1)[:, :, 0] > 0) & active
            ).sum()
        )
        for k, a in role.items()
    }
    score = {}
    for k, prob in pred.items():
        if not np.isfinite(prob).all() or prob.shape != (n, len(aux.TASKS)):
            raise ValueError("invalid prediction")
        err, nll = losses(prob[mask], y[mask])
        score[k] = err[:, j]
        out["models"][k] = {
            name: np.average(values, 0, weights=m).tolist()
            for name, values in [("brier", err), ("bce", nll), ("forecast", prob[mask])]
        }
    for k, err in score.items():
        if k != "typed":
            out["typed_minus"][k] = interval(score["typed"] - err, s[mask], m)
    if "refit_guide" in score:
        out["refit_guide_minus_standard"] = interval(
            score["refit_guide"] - score["refit_standard"], s[mask], m
        )
    return out


def main():
    import torch

    torch.set_num_threads(2)
    seen, rate = prior()
    batches = aux.chunks(aux.structure(("test",)), "typed")
    keys = [r for _, _, rows in batches for r in rows]
    if not {r[1] for r in keys} <= set(HOLD) or len(keys) != len(set(keys)):
        raise ValueError("panel mismatch")
    w, y, target = [
        np.concatenate([p[k].numpy().astype(float) for _, p, _ in batches])
        for k in ("mask", "y", "role")
    ]
    pred = {"constant": np.broadcast_to(rate, y.shape)}
    roles = {}
    for k in ARMS:
        p, r = predict(k, batches)
        pred.update(p)
        roles.update(r)
    train = aux.chunks(aux.structure(aux.TRAINING), "typed")
    for k in ("guide", "standard"):
        name = "refit_" + k
        pred[name], roles[name] = recalibrate(k, train, batches)
    fresh = np.array([frozenset((a, b)) not in seen for *_, a, b in keys])
    cuts = {
        "all": np.ones(len(keys), bool),
        "fresh": fresh,
        "seen": ~fresh,
        **{h: np.array([r[0] == h for r in keys]) for h in ROLES},
    }
    results = {
        k: report(keep, keys, pred, roles, y, target, w) for k, keep in cuts.items()
    }
    write(
        Path("results/graph20-predict.json"),
        {
            "tasks": list(aux.TASKS),
            "simulated_training_pairs": len(seen),
            "fit_rates": rate.tolist(),
            "groups": results,
        },
    )
    for k, r in results.items():
        print(
            k, r["streams"], r.get("positives"), r.get("typed_minus", {}).get("plain")
        )


if __name__ == "__main__":
    main()
