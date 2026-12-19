"""Follow the first intervention only. Account for losses and limited event coverage."""

import json
from collections import Counter
from pathlib import Path

from g6_run import graph
from g9_use import evidence, linked
from g10_pairs import first_change
from g18_typed import signature, vocabulary
from g19_run import EXTRA, FOLDER, ROLES, read, write


def chain(g, j, catalog, vocab):
    selected = g["picks"][j]
    kind, index = selected[2][selected[3]]
    if kind != 17:
        raise ValueError("graph should preserve skip")
    offer = catalog["targets"].get(str(index))
    edges = linked(g["kg"][j][1], offer, catalog["sources"])
    links, codes, roles = vocab
    stats = Counter(switched=1, linked=int(bool(edges)))
    if not edges:
        return stats
    tags = set()
    held_needs = offer_needs = False
    for a, b in edges:
        on, hn = signature(links, codes, offer, b if a == offer else a)
        held_needs |= bool(hn)
        offer_needs |= bool(on)
        tags.update(roles[idx] for idx in on + hn)
    stats["held_needs"] += int(held_needs)
    stats["offer_needs"] += int(offer_needs)
    stats["already_owned"] += int(offer in g["kg"][j][1])
    for tag in tags:
        stats["type_" + tag] += 1
    if not g["won"]:
        return stats
    stats["linked_win"] += 1
    deck = {name for name, _ in g["deck"]}
    retained = {p for p in edges if set(p) <= deck}
    if len(g["bosses"]) != 2:
        raise ValueError("missing terminal combat")
    played = set()
    paid = []
    passed = set()
    for b in g["bosses"].values():
        names, flow, hit = evidence(b)
        played.update(p for p in retained if set(p) <= names)
        passed.update(flow & retained)
        paid.append(hit & edges)
    realized = paid[0] | paid[1]
    if not (realized & retained) <= passed <= played <= retained <= edges:
        raise ValueError("impossible chain")
    stats.update(
        retained=int(bool(retained)),
        together=int(bool(played)),
        relay=int(bool(passed)),
        paid=int(bool(retained & realized)),
        any_paid=int(bool(realized)),
        repeat=int(bool(retained & paid[0] & paid[1])),
    )
    return stats


def main():
    catalog = graph()
    vocab = vocabulary(catalog)
    out = {}
    for src, a, b in [
        ("weight", "guide", "off"),
        ("weight", "heavy", "guide"),
        ("mixer", "unmixed", "guide"),
    ]:
        pair = f"{a}-{b}"
        ref = json.loads(Path(f"results/graph19-{src}-pairs.json").read_text())[pair]
        rows = out[pair] = {}
        for h in ROLES:
            rows[h] = {k: Counter() for k in (a, b)}
            for seed in EXTRA:
                l, r = [read(FOLDER / k / f"{h}-{seed}.gz")[0] for k in (a, b)]
                j = first_change(l, r)
                if j is None:
                    continue
                for k, g in ((a, l), (b, r)):
                    rows[h][k].update(chain(g, j, catalog, vocab))
            counts = Counter(ref[h])
            for k, side in ((a, "on"), (b, "off")):
                c = rows[h][k]
                if (c["switched"], c["linked"], c["any_paid"]) != (
                    counts["changed"],
                    counts["linked_" + side],
                    counts["paid_" + side],
                ):
                    raise ValueError("mismatched switch counts")
    write(Path("results/graph19-follow.json"), out)


if __name__ == "__main__":
    main()
