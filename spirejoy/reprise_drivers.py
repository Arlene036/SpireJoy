"""Post-evaluation only. Describe the recurring outputs of high-scoring wins."""

import json
from collections import Counter
from pathlib import Path

from pulse_reward import Pulse, measure, norm_styles, raw_styles
from pulse_trace import account
from reprise_trial import DEV, POLICIES, ROOT, actors
from soft_fit import check
from switch_reward import shares
from v9_collect import ROLES, digest, read

STYLES = ("burst", "cycle", "combo")


def leading(bosses):
    (_, a), (_, b) = map(shares, bosses)
    overlap = a & b
    if not overlap:
        return "unresolved", 0.0
    winners = [
        name for name, v in overlap.items() if abs(v - max(overlap.values())) < 1e-10
    ]
    return (winners[0] if len(winners) == 1 else "tied"), max(overlap.values())


def audit(
    path,
    *,
    root=ROOT,
    starts=DEV,
    labels=POLICIES,
    actor_fn=actors,
    control="paired_win",
):
    reference = json.loads(path.read_text())
    result = {"report": digest(path), "roles": {}}
    for role in ROLES:
        rule = Pulse(role)
        facts = {}
        for label in labels:
            folder = root / ("eval-" + label)
            files = actor_fn(label)
            check(folder, files, starts, "eval")
            if [digest(p) for p in files] != reference["actors"][label]:
                raise ValueError("unexpected model")
            rows = []
            for idx in starts:
                (g,) = read(folder / f"{role}-{idx}.gz")
                if not g["won"]:
                    rows.append(None)
                    continue
                x = measure(g)
                scores = norm_styles(raw_styles(x), rule.reference["knots"])
                style = STYLES[scores.index(max(scores))]
                rows.append(
                    (
                        rule.score(x) >= rule.reference["cut"],
                        style,
                        *leading(g["bosses"].values()),
                        sum((account(b) for b in g["bosses"].values()), Counter()),
                    )
                )
            p = reference["roles"][role]["policies"][label]
            if (
                sum(r is not None for r in rows) != p["wins"]
                or sum(bool(r and r[0]) for r in rows) != p["proxy_high"]
            ):
                raise ValueError("incorrect endpoints")
            facts[label] = rows
        result["roles"][role] = {}
        for label, rows in facts.items():
            groups = {}
            for r, other in zip(rows, facts[control], strict=True):
                if not r:
                    continue
                for group in [
                    "wins",
                    *(["high"] if r[0] else []),
                    *(["new_high"] if r[0] and not (other and other[0]) else []),
                ]:
                    d = groups.setdefault(
                        group,
                        {
                            "style": Counter(),
                            "output": Counter(),
                            "damage": Counter(),
                            "share_sum": 0.0,
                        },
                    )
                    d["style"][r[1]] += 1
                    d["output"][r[2]] += 1
                    d["share_sum"] += r[3]
                    d["damage"].update(
                        {k: r[4][k] for k in ("total", "traced", "outside", "unmarked")}
                    )
            result["roles"][role][label] = groups
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path("results/reprise.json")), indent=2, allow_nan=False))
