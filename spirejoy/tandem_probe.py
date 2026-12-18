"""Post-fit actor sensitivity. Never modifies a game, score, or training example."""

from collections import Counter, defaultdict

import numpy as np

from effect_rules import load_vocab
from joyrm import RewardModel
from junction_data import write
from relay_context import inventory
from replica_probe import scores
from tandem_checks import weights
from tandem_collect import ROOT
from v9_collect import ROLES, digest


def swap(row, i, ident, column):
    if i in row["pool_tok"] or i in row["cls_tok"]:
        raise ValueError("intervention would overwrite an option or pool")
    cats = row["cat"].copy()
    cats[i, column] = ident
    return dict(row, cat=cats)


def examples(role, net):
    from v8_model import N

    vocab = load_vocab()
    c = N.C
    judge = RewardModel()
    col = c.XC["X_ID_MAIN"]
    multi = c.PRIOR_COLUMNS.index("HITS")
    donor = "SNECKO_SKULL" if role == "Silent" else "VAJRA"
    refs = ("JUZU_BRACELET", "ANCHOR", donor)
    rows = list(inventory(role))
    ids = {}
    for _, _, r, _ in rows:
        for i in np.flatnonzero(r["sec"] == c.SEC["RELIC"]):
            k = r["cat"][i, col]
            if vocab[k][1] in refs:
                token = r["cat"][i].copy()
                token[col] = 0
                ids[vocab[k][1]] = (
                    k,
                    token.tobytes(),
                    r["cont"][i].tobytes(),
                    int(r["tok_flags"][i]),
                )
    if set(ids) != set(refs) or len({v[1:] for v in ids.values()}) != 1:
        raise ValueError("different nonidentity fields")
    natural = []
    swapped = []
    for seed, _, r, _ in rows:
        act = r["act"]

        def card(i, r=r):
            return (
                vocab[r["cat"][i, col]][1],
                bool(r["cat"][i, c.SCTX_SLOTS.index("upgraded")] == 1),
            )

        if act == 3:
            deck = []
            for i in np.flatnonzero(r["sec"] == c.SEC["DECK"]):
                deck.extend(
                    [card(i)] * round(float(r["cont"][i, c.SCTX_C["COUNT"]]) * 5)
                )
            b = judge.build(deck)["build"]
            options = [judge.build([*deck, card(i)])["build"] for i in r["cls_tok"][:3]]
            natural.append((r, b >= 0.7, max(options) > b + 1e-6))
        offers = [
            i
            for i, (kind, k) in enumerate(r["opts"])
            if kind == 17
            and (
                vocab[k][1].removesuffix("_CARD") in ("ENVENOM", "CORROSIVE_WAVE")
                if role == "Silent"
                else float(net.prior[k, multi]) > 0.200001
            )
        ]
        if not offers or len(offers) > 1:
            continue
        relics = np.flatnonzero(r["sec"] == c.SEC["RELIC"])
        if set(r["cat"][relics, col]) & {t[0] for t in ids.values()}:
            continue
        for i in relics[1:]:
            check = r["cat"][i].copy()
            check[col] = 0
            if (check.tobytes(), r["cont"][i].tobytes(), int(r["tok_flags"][i])) == ids[
                donor
            ][1:]:
                variants = [swap(r, i, ids[a][0], col) for a in refs]
                swapped.append(
                    (seed, offers[0], vocab[r["opts"][offers[0]][1]][1], variants)
                )
                break
    return natural, swapped, refs


def measure(net, natural, swapped):
    skip = defaultdict(Counter)
    zz = scores(net, [r for r, *_ in natural])
    for (_, ready, improves), z in zip(natural, zz, strict=True):
        for key in (
            ("ready" if ready else "other"),
            ("ready" if ready else "other") + ("_improves" if improves else "_flat"),
        ):
            skip[key].update(menus=1, skip=int(np.argmax(z) == 3))
    out = defaultdict(list)
    counts = defaultdict(set)
    if swapped:
        zz = np.asarray(
            scores(net, [v for *_, variants in swapped for v in variants])
        ).reshape(-1, 3, 4)
        for (seed, i, name, _), z in zip(swapped, zz, strict=True):
            margin = z[:, i] - np.delete(z, i, axis=1).max(axis=1)
            for key in ("all", name):
                counts[key].add(seed)
                out[key].append(margin)
    detail = {}
    for key, vals in out.items():
        m = np.array(vals)
        detail[key] = {
            "menus": len(vals),
            "openings": len(counts[key]),
            "top": (m > 0).sum(0).tolist(),
            "margin": m.mean(0).tolist(),
            "higher_than_both": int(np.sum(m[:, 2] > m[:, :2].max(1) + 1e-6)),
        }
    return {"stop": skip, "swap": detail}


def main(root=ROOT, get_weights=weights):
    import torch

    from v8_model import read_policy

    torch.set_num_threads(1)
    actors = {k: get_weights(k)[-1] for k in ("instinct", "binary", "rules")}
    nets = {k: read_policy(p)[0].eval() for k, p in actors.items()}
    data = {"actors": {k: digest(v) for k, v in actors.items()}}
    for role in ROLES:
        a, b, refs = examples(role, nets["instinct"])
        data[role] = {"order": list(refs)}
        for k, net in nets.items():
            result = measure(net, a, b)
            data[role][k] = result
            print(role, k, result["swap"].get("all"), dict(result["stop"]), flush=True)
    write(root / "probe.json", data)


if __name__ == "__main__":
    main()
