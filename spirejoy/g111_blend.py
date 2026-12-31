"""Post hoc, no training. Test fixed mixtures on the very same suffixes."""

import json
from pathlib import Path
from statistics import mean

from g26_eval import HEROES, encode
from g111_bank import BASE
from g111_hold import ACTORS, RESULT, summarize
from g111_play import home
from v8_collect import digest

OUT = Path("results/graph111-blend.json")
MIX = (0.0, 0.05, 0.10, 0.25, 0.50, 1.0)


def combine(rows, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("invalid mixture")
    return [[*r[:8], alpha * r[7] + (1 - alpha) * r[8], *r[9:]] for r in rows]


def first_loss(menus, h):
    # All arms fail to clear even the first new encounter. The cleared portion
    # of the prefix is identical, so its contribution to any contrast cancels.
    old = []
    for r in menus:
        if r["hero"] != h or any(z[-1] for z in r["values"]):
            continue
        n = r["options"]
        if any(z[0] for z in r["values"]) or len(r["values"]) != n * 4:
            raise ValueError("bad battle count")
        y = [v[1] for v in r["values"]]
        by_option = [mean(y[i::n]) for i in range(n)]
        old.append((max(by_option) - min(by_option)) / 2)
    return [
        {
            "alpha": alpha,
            "n": len(old),
            "distinguishable": sum(alpha * x > 1e-7 for x in old),
            "mean_spread": alpha * mean(old) if old else None,
        }
        for alpha in MIX
    ]


def report():
    held = json.loads(RESULT.read_text())
    res = {"code": digest(Path(__file__)), "held": digest(RESULT), "policies": {}}
    for k in ACTORS:
        p = BASE / f"repeat-{k}.json"
        if held[k]["file"] != digest(p):
            raise ValueError("changed replays")
        _, rows = json.loads(p.read_text())
        stats = {}
        for h in HEROES:
            group = [r for r in rows if r[0] == h and r[2] == "held"]
            values = []
            for alpha in MIX:
                summary = summarize(combine(group, alpha))
                v = summary["values"]
                values.append(
                    {
                        "alpha": alpha,
                        "eligible": summary["eligible"],
                        "reversed": v["earned_reversed"],
                        "tied": v["earned_tie"],
                        "gap": v["earned_gap"],
                    }
                )
            stats[h] = values
        res["policies"][k] = stats
    log = home("local") / "train.jsonl"
    menus = [
        r for b in map(json.loads, log.read_text().splitlines()) for r in b["outcomes"]
    ]
    res["training_log"] = digest(log)
    res["first_loss"] = {h: first_loss(menus, h) for h in HEROES}
    return res


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
