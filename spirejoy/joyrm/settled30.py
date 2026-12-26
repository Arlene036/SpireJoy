"""Capped delayed credit from public combat observations. No card identity queries."""

from collections import Counter, defaultdict
from statistics import mean

from joyrm.scratch27 import evaluate as baseline
from joyrm.scratch27 import fight
from v9_score import raw

WEIGHTS = {"burst": 0.35, "chain": 0.30, "flow": 0.20, "reuse": 0.15}


def window(b, full):
    if not full:
        return 8
    return max(8, max((event[0] for _, event in b["events"]), default=0))


def scalar(axes):
    return sum(axes[k] * w for k, w in WEIGHTS.items())


def statuses(snapshot):
    return {
        (target, kind, uid): amount
        for target, items in snapshot
        for kind, uid, amount in items
    }


def trace(b, *, shifted=False, limit=8):
    """Only match fully observed poison stacks. Shift is a falsification control.

    An unrelated increase, source ambiguity or a changed status ID invalidates the match.
    A later productive play can recover the source of a generated or newly marked card.
    """
    events = b["events"]
    seen = b["observed"]
    if len(events) != len(seen):
        raise ValueError("observation gap")
    stack = []
    confirmed = {}
    installs = defaultdict(set)
    granted = {}
    paid = set()
    ticks = []
    edges = []
    discards = {}
    end = {t: i for i, (t, _, _, e) in events if e[0] == "finish"}

    def reconcile(snapshot):
        observed = statuses(snapshot)
        for key, (n, _) in list(confirmed.items()):
            actual = observed.get(key, 0)
            if not 0 < actual <= n:
                del confirmed[key]
            else:
                confirmed[key] = (actual, confirmed[key][1])
        return observed

    for i, (t, _, _, a) in events:
        if t > limit:
            break
        tag = a[0]
        if tag == "play":
            before = reconcile(a[5])
            if stack:
                stack[-1]["nested"] = True
            stack.append(
                {
                    "uid": a[1],
                    "i": i,
                    "before": before,
                    "nested": False,
                    "grants": Counter(),
                }
            )
            if a[1] in granted:
                src, mark, mode = granted[a[1]]
                if mode == "generated" or (
                    a[3] and a[1] in seen[i][1] and discards.get(a[1], -1) > mark
                ):
                    edges.append((src, i, mode))
        elif tag == "discard":
            discards[a[1]] = i
        elif tag == "power" and a[2] > 0:
            who, by = a[4]
            if who == "self":
                installs[a[1]].add(stack[-1]["i"] if len(stack) == 1 else None)
            elif a[1] == "Poison" and stack and by in ("self", None):
                stack[-1]["grants"][who, a[1]] += a[2]
        elif tag == "finish":
            slot = stack.pop()
            if slot["uid"] != a[1]:
                raise ValueError("misaligned status observation")
            after = statuses(a[3])
            for key, n in after.items():
                prior = slot["before"].get(key, 0)
                if n <= prior:
                    continue
                matched = slot["grants"][key[:2]]
                # Do not guess how much of a mixed or changing pool to credit.
                if (
                    not slot["nested"]
                    and n - prior == matched
                    and (prior == 0 or confirmed.get(key, (0,))[0] == prior)
                ):
                    confirmed[key] = (n, slot["i"] if not prior else None)
            reconcile(a[3])
        elif tag == "flash" and a[2] == "self" and not stack and i + 1 < len(events):
            origins = installs[a[1]]
            if len(origins) != 1 or None in origins:
                continue
            origin = next(iter(origins))
            new = set(seen[i + 1][1]) - set(seen[i][1])
            if (
                len(new) == 1
                and events[i + 1][1][0] == t
                and i
                and events[i - 1][1][3][0] == "finish"
                and events[i - 1][1][3][1] in new
            ):
                granted[next(iter(new))] = (origin, i, "marked")
            for j in range(i + 1, len(events)):
                turn, _, _, e = events[j][1]
                if turn != t or e[0] != "gen" or e[3] != "hand" or not e[4]:
                    break
                granted[e[1]] = (origin, i, "generated")
        elif tag == "hit" and not a[4] and not stack and t in end and i > end[t]:
            dealer, amount, view = a[5]
            loss = max(0, a[2] - max(0, a[3]))
            if dealer is not None or not 0 < loss <= amount or (t, a[1]) in paid:
                continue
            candidates = [
                (a[1], kind, uid)
                for kind, uid, n in view
                if kind == "Poison" and n == amount + int(shifted)
            ]
            if len(candidates) != 1:
                continue
            key = candidates[0]
            if key not in confirmed or confirmed[key][0] != amount + int(shifted):
                continue
            paid.add((t, a[1]))
            ticks.append((i, confirmed[key][1], loss))
    return ticks, edges


def credit(b, base=None, *, limit=8):
    base = fight(b, limit=limit) if base is None else base
    if not any(
        e[0] == "flash" or (e[0] == "hit" and not e[4])
        for _, (_, _, _, e) in b["events"]
    ):
        return base, Counter()
    ticks, links = trace(b, limit=limit)
    if not ticks and not links:
        return base, Counter()
    path = raw(b, limit, True)
    events = b["events"]
    nodes = path["nodes"]
    hits = Counter()
    productive = set()
    evidence = Counter()
    extension = defaultdict(set)
    for i, node, n in [*path["ledger"], *ticks]:
        t, _, _, event = events[i][1]
        productive.add(node)
        if event[0] == "hit":
            hits[t] += n
    for i, node, n in ticks:
        evidence["ticks"] += 1
        evidence["damage"] += n
        if node is None:
            continue  # Multiple witnessed grants. No unique resource provenance.
        for parent in path["parents"][node]:
            if nodes[parent] != nodes[node]:
                extension[events[i][1][0]].add((nodes[parent], nodes[node]))
    for source, node, mode in links:
        if node in productive and nodes[source] != nodes[node]:
            # A persistent producer counts once per beneficiary type and turn window.
            extension[events[node][1][0]].add(
                (
                    nodes[source],
                    (nodes[source], events[node][1][3][2])
                    if mode == "generated"
                    else nodes[node],
                )
            )
            evidence[mode] += 1
    result = dict(base)
    result["burst"] = min(1, max(hits.values(), default=0) / 60)
    if result["burst"]:
        all_edges = {
            t: set(path["edges"].get(t, [])) | extension[t] for t in range(limit + 1)
        }
        result["chain"] = min(
            1,
            max(len(all_edges[t] | all_edges[t - 1]) for t in range(1, limit + 1)) / 3,
        )
    if any(result[k] < base[k] for k in base):
        raise ValueError("lost a witnessed contribution")
    evidence["changed"] = int(result != base)
    return result, evidence


def evaluate(game, *, full=False):
    r = baseline(game)
    rows = [credit(b, limit=window(b, full))[0] for b in game["bosses"].values()]
    if rows:
        r["axes"] = {k: mean(x[k] for x in rows) for k in WEIGHTS}
        r["joy"] = scalar(r["axes"])
    return r
