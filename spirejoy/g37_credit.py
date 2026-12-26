"""Training only. Retain the unmodified J in logs and evaluation."""

from collections import Counter

from g36_objective import observe


def weight(arm, step):
    return max(0.0, min(1.0, (144 - step) / 48)) if arm == "course" else 0.0


def adjust(g, alpha):
    # pack uses .5*(joy+won), so add twice the intended increment in a copy.
    bonus = 0.50 * min(g["cleared"] / 10, 1) + 0.25 * min(g["acts"], 2)
    return dict(g, joy=g["joy"] + 2 * alpha * bonus)


def prepare(episodes, alpha):
    panels = []
    natural = []
    rehearsals = []
    extra = Counter()
    price = Counter()
    for g, rows, practice, counts in episodes:
        current = []
        extra.update(counts)
        rehearsals.extend(practice)
        for r in rows:
            if "tactics" in r:
                for x in r["tactics"]:
                    x["value"] = float(x["clear"])
                panels.append(r)
            if not (r["sample"] or "edge" in r):
                continue
            if "trials" in r:
                trials = r["trials"]
                n = r["n_classes"]
                if (
                    len(trials) != 3
                    or any(len(t) != n for t in trials)
                    or "edge" not in r
                ):
                    raise ValueError("incomplete draft")
                price.update(menus=1, options=n, draws=3 * n)
                for t in trials:
                    price.update(
                        wins=sum(a["won"] for a in t),
                        act1=sum(a["acts"] > 0 for a in t),
                        act2=sum(a["acts"] > 1 for a in t),
                    )
                q = []
                for col in zip(*trials, strict=True):
                    ys = [adjust(v, alpha) for v in col]
                    q.append(
                        {
                            k: sum(a[k] for a in ys) / 3
                            for k in ("joy", "won", "cleared", "acts")
                        }
                    )
                current.append(dict(r, branches=q))
            else:
                current.append(r)
        natural.append((adjust(g, alpha), current))
    return natural, panels, rehearsals, dict(extra), dict(price), observe(natural)
