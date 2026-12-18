"""V9-3. Resolve public-event intervals offline, with no policy or card lookups.

Only direct play scopes and UID-bound transfers are credited. Latent scaling,
passive setup and uninstrumented returns are unknown. No magnitude bonus.
"""

import json
from collections import Counter, defaultdict, deque

import numpy as np

from v9_collect import CAL, ROLES, ROOT, read

DIMS = ("access", "sustain", "link")


class Lots:
    """FIFO. Reconcile against the actual resource balance at each mutation."""

    def __init__(self):
        self.lots = deque()

    def align(self, balance):
        known = sum(n for n, _ in self.lots)
        if balance != known:
            # Unobserved reset, capacity change or external resource. Drop attribution.
            self.lots.clear()
            if balance > 0:
                self.lots.append((balance, None))

    def gain(self, n, after, source):
        n = max(0, min(n, after))
        self.align(after - n)
        if n:
            self.lots.append((n, source))

    def use(self, n, after):
        self.align(n + after)
        while n > 0 and self.lots:
            left, source = self.lots.popleft()
            used = min(left, n)
            if left > used:
                self.lots.appendleft((left - used, source))
            n -= used
            if source is not None:
                yield source, used


def raw(boss, k=8, detail=False):
    """Use k=None for all observed turns. The reference window ends on turn 8."""
    events = boss["events"]
    if not events or events[0][1][3][0] != "begin":
        raise ValueError("missing encounter start")
    entered, discard, generated, identity = {}, {}, {}, {}
    parents, arrivals, nodes = {}, {}, {}
    stack = []
    edges = defaultdict(set)
    used = defaultdict(set)
    extra = defaultdict(set)
    paid = set()
    energy, block = Lots(), Lots()
    last = 0
    stats = Counter()
    ledger = []
    confirmed = set()

    def settle(node, outcome, amount):
        # Each outcome is spent only once. Ancestors get reachability, never a
        # second copy of the amount. Distinct instances, even for identical IDs.
        if node is None or amount <= 0 or (k is not None and t > k):
            return
        pending = [node]
        while pending:
            n = pending.pop()
            if (n, t) in confirmed:
                continue
            confirmed.add((n, t))
            u = nodes[n]
            if arrivals[n]:
                at, kind, _ = arrivals[n]
                used[at].add(u)
                if kind == "extra":
                    extra[at].add(u)
            for src in parents[n]:
                if src >= n or src not in nodes:
                    raise ValueError("invalid predecessor")
                left = identity.get(nodes[src], nodes[src])
                right = identity.get(u, u)
                if left != right:
                    edges[t].add((left, right))
                pending.append(src)
        if detail:
            ledger.append((outcome, node, amount))

    for i, (idx, (turn, en, shield, a)) in enumerate(events):
        # Some encounters initialize powers before start_combat. Round zero
        # following the previous lethal hit belongs to no player turn.
        if turn == 0 and last and i == idx and a[0] == "power":
            stats["pre_begin_powers"] += 1
            continue
        if i != idx or turn < last or (i > 0 and a[0] == "begin"):
            raise ValueError("duplicate, gap or misplaced event")
        if turn != last:
            # Never carry attribution through an unobserved turn reset.
            energy, block = Lots(), Lots()
            paid.clear()
            discard.clear()
        last = turn
        t = max(turn, 1)
        tag = a[0]
        source = stack[-1] if stack else None
        if tag in ("draw", "gen", "discard", "burn", "play", "finish"):
            u = a[1]
            if u <= 0:
                raise ValueError("missing instance")
        if tag == "gen":
            generated[u] = source if a[4] else None
            if generated[u] is not None:
                identity[u] = (nodes[source], a[2])
            if a[3] == "hand":
                entered[u] = (t, "generated", generated[u])
        elif tag == "draw":
            entered[u] = (t, "regular" if a[3] else "extra", None if a[3] else source)
            discard.pop(u, None)
            stats["draws"] += 1
            stats["extra_draws"] += int(not a[3])
        elif tag == "discard":
            discard[u] = (entered.pop(u, None), source)
            stats["discards"] += 1
        elif tag == "burn":
            entered.pop(u, None)
            discard.pop(u, None)
        elif tag == "play":
            nodes[i] = u
            arrival = entered.pop(u, None)
            pred = set()
            if a[3] and u in discard:
                arrival, src = discard.pop(u)
                if src is not None:
                    pred.add(src)
                    stats["discard_auto"] += 1
            if arrival and arrival[2] is not None:
                pred.add(arrival[2])
            if not a[3]:
                pred.update(paid)
                paid.clear()
            arrivals[i] = arrival
            parents[i] = pred
            stack.append(i)
            stats["plays"] += 1
            stats["unlinked_entry"] += int(arrival is None)
        elif tag == "finish":
            if not stack or nodes[stack.pop()] != u:
                raise ValueError("unbalanced play")
        elif tag == "gain":
            energy.gain(a[1], en, source)
        elif tag == "spend":
            paid.update(node for node, _ in energy.use(a[1], en))
        elif tag == "hit" and a[4]:
            amount = max(0, a[2] - max(0, a[3]))
            stats["out_of_scope_hits"] += int(source is None and amount > 0)
            settle(source, i, amount)
        elif tag == "block":
            block.gain(a[1], shield, source)
        elif tag == "incoming":
            for node, amount in block.use(a[1], shield):
                settle(node, i, amount)
    if stack:
        raise ValueError("unfinished play")
    length = max(1, last) if k is None else min(k, max(1, last))
    sustain = max(
        (min(len(extra[t]), len(extra[t + 1])) for t in range(1, length)), default=0
    )
    links = max(len(edges[t - 1] | edges[t]) for t in range(1, length + 1))
    out = {
        "access": len(used[1]) + 0.5 * len(used[2]),
        "sustain": sustain,
        "link": links,
        "setup": None,
        "scaling": None,
        "turns": last,
        "boss": boss["boss"],
        "stats": dict(stats),
    }
    if detail:
        out.update(
            ledger=ledger,
            parents={i: sorted(p) for i, p in parents.items()},
            nodes=nodes,
            arrivals=arrivals,
            effective=[len(used[t]) for t in range(1, length + 1)],
            extra=[len(extra[t]) for t in range(1, length + 1)],
            edges={t: sorted(v, key=str) for t, v in edges.items()},
        )
    return out


def fights(game, k=8, detail=False):
    if game["won"] and len(game["bosses"]) != 2:
        raise ValueError("incomplete winning A10 boss record")
    return [raw(game["bosses"][i], k, detail) for i in sorted(game["bosses"], key=int)]


def calibrate(samples):
    table = {}
    for role, rows in samples.items():
        table[role] = {}
        for boss in ["*", *sorted({r["boss"] for r in rows})]:
            group = [r for r in rows if boss == "*" or r["boss"] == boss]
            bounds = {"count": len(group)}
            for d in DIMS:
                if len(group) >= 100:
                    lo, hi = np.quantile([r[d] for r in group], [0.5, 0.95])
                    if hi > lo:
                        bounds[d] = [float(lo), float(hi)]
                if boss == "*" and d not in bounds:
                    raise ValueError(f"no calibration {role} {d}")
            table[role][boss] = bounds
    return table


def score(rows, table, role):
    by = table[role]
    per = []
    for row in rows:
        dims = {}
        for d in DIMS:
            lo, hi = by.get(row["boss"], {}).get(d, by["*"][d])
            dims[d] = min(1.0, max(0.0, (row[d] - lo) / (hi - lo)))
        per.append(dims)
    best = {d: max((r[d] for r in per), default=0.0) for d in DIMS}
    value = max(best.values())
    return {
        "S": value,
        "best": best,
        "per": per,
        "top": [d for d, v in best.items() if v == value],
        "last": max(per[-1].values()) if per else 0.0,
    }


def two_scores(result, won):
    if not won:
        return 0.0, 0.0
    if len(result["per"]) != 2:
        raise ValueError("both boss scores required")
    a, b = (max(row.values()) for row in result["per"])
    if not 0 <= min(a, b) <= max(a, b) <= 1 or max(a, b) != result["S"]:
        raise ValueError("invalid encounter score")
    return max(a, b), (a + b) / 2


def reward(won, s, alpha):
    return float(won) * ((1 - alpha) + alpha * s)


def main():
    samples = defaultdict(list)
    audit = []
    for role in ROLES:
        for s in CAL:
            (g,) = read(ROOT / "cal" / f"{role}-{s}.gz")
            try:
                rows = fights(g)
            except ValueError as err:
                raise ValueError((role, s, str(err))) from err
            if g["won"]:
                samples[role].extend(rows)
                audit.append((role, s, rows, g))
    table = calibrate(samples)
    summary = {}
    with (ROOT / "calibration-audit.jsonl").open("w") as f:
        for role in ROLES:
            group = []
            for who, s, rows, g in audit:
                if who != role:
                    continue
                result = score(rows, table, who)
                result.update(
                    k12=score(fights(g, 12), table, who)["S"],
                    full=score(fights(g, 10000), table, who)["S"],
                    access=result["best"]["access"],
                )
                result["R"] = reward(True, result["S"], 0.8)
                group.append(result)
                print(json.dumps([who, s, rows, result]), file=f)
            tops = Counter("tie" if len(x["top"]) > 1 else x["top"][0] for x in group)
            summary[role] = dict(
                wins=len(group),
                n=len(CAL),
                tops=dict(tops),
                full_score=sum(x["S"] == 1 for x in group),
                turns=float(np.mean([r["turns"] for r in samples[role]])),
                **{
                    d: float(np.mean([x[d] for x in group]))
                    for d in ["S", "k12", "full", "last", "access"]
                },
            )
    print(summary)
    for name, obj in [("calibration", table), ("summary", summary)]:
        p = ROOT / f"{name}.json"
        text = json.dumps(obj, sort_keys=True, indent=2)
        if p.exists() and p.read_text() != text:
            raise ValueError("frozen calibration changed")
        p.write_text(text)


if __name__ == "__main__":
    main()
