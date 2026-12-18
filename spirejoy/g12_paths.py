"""Stratify the first different choice without selecting by card name or result."""

from collections import Counter
from pathlib import Path

from g6_run import graph
from g9_collect import ROLES, read, write
from g9_use import evidence, linked
from g10_pairs import first_change
from g11_eval import wait_for
from g12_run import OUT, TEST
from kg_report import Pulse, load_vocab, mesh_observe, strip, thin

PAIRS = (("joint", "off"), ("double", "joint"), ("joint", "bypass"))
DEST = Path("results/graph12-paths.json")


def reason(pick, features):
    action = pick[3]
    if pick[2][action][0] == 18:
        return "skip"
    gap, supply = features[action][0], features[action][4]
    if gap and supply:
        return "both"
    return "gap" if gap else "supply" if supply else "other"


def outcome(g, pulse):
    if not g["won"]:
        return False, set()
    raw = {k: v for k, v in g.items() if k != "kg"}
    high = pulse.target(thin(mesh_observe.strip(strip(raw)))) >= pulse.reference["cut"]
    paid = set().union(*(evidence(b)[2] for b in g["bosses"].values()))
    return bool(high), paid


def audit(g, j, flag, cat):
    p = g["picks"][j]
    _, held, _, _, x, _ = g["kg"][j]
    kind, v = p[2][p[3]]
    chosen = cat["targets"].get(str(v)) if kind == 17 else None
    tag = reason(p, x)
    pairs = linked(held, chosen, cat["sources"])
    high, paid = flag
    deck = {c for c, _ in g["deck"]}
    verified = [q for q in sorted(pairs & paid) if set(q) <= deck]
    return {
        "index": p[3],
        "reason": tag,
        "won": g["won"],
        "high": high,
        "transfers": verified,
    }


def main():
    catalog = graph()
    vocab = load_vocab()
    results = {}
    for hero in ROLES:
        pulse = Pulse(hero)
        groups = {
            a + "-" + b: {"paths": {}, "reasons": {}, "first": {}} for a, b in PAIRS
        }
        for s in TEST:
            runs = {}
            flags = {}
            for k in ("joint", "off", "double", "bypass"):
                path = OUT / k / f"{hero}-{s}.gz"
                wait_for(path)
                (runs[k],) = read(path)
                flags[k] = outcome(runs[k], pulse)
            for a, b in PAIRS:
                item = groups[a + "-" + b]
                g = runs[a]
                j = first_change(g, runs[b])
                if j is None:
                    continue
                x, y = [audit(runs[k], j, flags[k], catalog) for k in (a, b)]
                kind = (
                    "take"
                    if y["reason"] == "skip"
                    else "skip"
                    if x["reason"] == "skip"
                    else "replace"
                )
                for label, key in [("paths", kind), ("reasons", x["reason"])]:
                    item[label].setdefault(key, Counter()).update(
                        n=1,
                        win_a=x["won"],
                        win_b=y["won"],
                        high_a=x["high"],
                        high_b=y["high"],
                        paid_a=int(bool(x["transfers"])),
                        paid_b=int(bool(y["transfers"])),
                    )
                if kind not in item["first"]:
                    act, floor, opts, _, _ = g["picks"][j]
                    names = ["SKIP" if t == 18 else vocab[v][1] for t, v in opts]
                    item["first"][kind] = {
                        "seed": s,
                        "act": act,
                        "floor": floor,
                        "held_count": len(g["kg"][j][1]),
                        "offers": names,
                        "a": x,
                        "b": y,
                    }
        results[hero] = groups
        print(hero, groups["joint-off"]["paths"], flush=True)
    examples = {
        h: {k: v.pop("first") for k, v in groups.items()}
        for h, groups in results.items()
    }
    write(OUT / "first-examples.json", examples)
    write(DEST, results)


if __name__ == "__main__":
    main()
