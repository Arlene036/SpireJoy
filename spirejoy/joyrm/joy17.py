"""Independent terminal scorer. Link generated objects and recycled resources to outcomes."""

from collections import Counter, defaultdict
from math import sqrt
from statistics import mean

from joyrm.joy16 import Joy16RewardModel, payout
from joyrm.lineage import transfers
from joyrm.realized import timeline
from v9_score import raw


def reconcile(rows, total):
    """Each row is one effective hit. Multiple cooperating paths share its budget.

    A group key describes a mechanism, not a card. A producer ID supports a
    second activation only within the same combat and on a later turn.
    """
    if total <= 0:
        raise ValueError("unknown damage budget")
    seen = set()
    by_kind = Counter()
    turns = defaultdict(set)
    owners = defaultdict(set)
    sources = defaultdict(set)
    spent = 0
    for j, turn, damage, tags, providers in rows:
        if j in seen or damage <= 0 or turn <= 0 or not tags:
            raise ValueError("invalid or duplicate terminal receipt")
        spent += damage
        seen.add(j)
        for tag in sorted(tags):
            by_kind[tag] += damage / len(tags)
            turns[tag].add(turn)
            sources[tag].update(k[:3] for k in providers if k[0] == tag)
        for key in providers:
            owners[key[:3]].add((turn, key[3]))
    if spent > total:
        raise ValueError("outcomes exceed realized damage")
    sustained = sum(
        v for k, v in by_kind.items() if len(turns[k]) >= 2 and len(sources[k]) >= 2
    )
    returned = sum(
        d
        for _, turn, d, _, providers in rows
        if any(
            any(t < turn and act != k[3] for t, act in owners[k[:3]]) for k in providers
        )
    )
    mass = {k: v / total for k, v in by_kind.items()}
    return {
        "damage": spent,
        "by_kind": dict(by_kind),
        "turns": {k: len(v) for k, v in turns.items()},
        "mass": mass,
        "sustained": sustained,
        "later": returned,
        "output": sqrt(sum(v * v for v in mass.values())),
        "engine": sqrt(sum(v * min(1.0, len(turns[k]) / 2) for k, v in mass.items())),
        "repeat": sqrt(sustained / total),
        "reuse": sqrt(returned / total),
    }


def receipt(boss, old):
    events, plays = timeline(boss)
    graph = raw(boss, k=max(t for _, (t, *_) in events), detail=True)
    up, _, _ = transfers(boss, graph)
    start, n = boss["original"]
    originals = range(start, start + n)
    active = defaultdict(set)
    made = {}
    observed = boss["observed"]
    seen_draw = defaultdict(list)
    burns = []
    for p in plays.values():
        if p.uid not in originals or p.generated:
            continue
        for j, a in p.events["power"]:
            if a[3] and a[2] > 0:
                active[a[1]].add((p.uid, p.end))
        for j, a in p.events["burn"]:
            if a[1] in originals and a[1] != p.uid:
                burns.append(j)
    maker = {j: p for p in plays.values() for j, _ in p.events["gen"]}
    diagnostics = Counter()
    for j, (turn, _, _, a) in events:
        if a[0] == "draw":
            seen_draw[a[1]].append(j)
        if a[0] != "gen" or not a[4] or a[3] != "hand":
            continue
        # A status flash immediately before creation takes precedence over
        # any enclosing play. A stack of copies has no unique physical owner.
        origin = None
        prev = events[j - 1][1] if j else None
        # A single trigger can produce a contiguous batch of identical
        # objects. Never join across turns, interleaved effects or types.
        if (
            prev
            and prev[0] == turn
            and prev[3][0] == "gen"
            and prev[3][2:] == a[2:]
            and prev[3][1] in made
            and made[prev[3][1]][0] == j - 1
            and made[prev[3][1]][2][0] == "status"
        ):
            origin = made[prev[3][1]][2]
            diagnostics["batch_followers"] += 1
        elif (
            prev
            and prev[0] == turn
            and prev[3][0] == "flash"
            and observed[j - 1][0] == "self"
        ):
            options = {uid for uid, end in active[prev[3][1]] if 0 < end < j - 1}
            if options:
                origin = (
                    "status",
                    next(iter(options)) if len(options) == 1 else None,
                    j - 1,
                )
        elif (
            (parent := maker.get(j))
            and parent.uid in originals
            and not parent.generated
        ):
            origin = ("play", parent.uid, parent.i)
        if a[1] in made:
            raise ValueError("ambiguous generated ID")
        if origin:
            made[a[1]] = (j, a[2], origin)
        diagnostics["created"] += 1
    diagnostics["bound"] = len(made)
    paths = {}
    for i, p in plays.items():
        parents = {
            q
            for typ, q in up[i]
            if typ == "play"
            and q in paths
            and plays[q].turn == p.turn
            and plays[q].uid != p.uid
        }
        paths[i] = {i}.union(*(paths[q] for q in parents))
    before = {}
    last = {}
    rows = []
    origins = set()
    for j, i, d in graph["ledger"]:
        if i not in plays:
            continue
        p = plays[i]
        t, _, _, a = events[j][1]
        if a[0] != "hit" or t != p.turn or a[5][0] != "self" or d <= 0:
            continue
        tags = set()
        providers = set()
        for q in paths[i]:
            u = plays[q]
            if u.generated and u.uid in made:
                when, key, (_, uid, activation) = made[u.uid]
                if when < q and key == u.key:
                    tags.add("generation")
                    if uid is not None:
                        providers.add(("generation", "permanent", uid, activation))
                    origins.add(u.uid)
                    if i == q:
                        diagnostics["child_damage"] += d
            if (
                u.auto
                and u.source is not None
                and u.source in paths[i]
                and u.source < q
            ):
                tags.add("discard_trigger")
                if plays[u.source].uid in originals:
                    providers.add(
                        ("discard_trigger", "permanent", plays[u.source].uid, u.source)
                    )
                if q != i:
                    diagnostics["trigger_downstream"] += 1
            for kind, uid in up[q]:
                if kind in ("power", "relic") and uid is not None:
                    tags.add("installed_resource")
                    providers.add(
                        (
                            "installed_resource",
                            "permanent" if kind == "power" else kind,
                            uid,
                            q,
                        )
                    )
        if p.uid in originals and not p.generated:
            # Only count the return of an original that dealt real damage twice.
            # Suppress multi-hit repeats from a single play.
            if i not in before:
                before[i] = last.get(p.uid)
                last[p.uid] = p.end
            earlier = before[i]
            if (
                earlier
                and earlier < i
                and events[earlier][1][0] == t
                and burns
                and min(burns) < i
                and any(max(earlier, min(burns)) < k < i for k in seen_draw[p.uid])
            ):
                tags.add("redraw_after_exhaust")
                diagnostics["redraw_damage"] += d
        if tags:
            rows.append((j, t, d, tags, providers))
    diagnostics["productive_children"] = len(origins)
    return {**reconcile(rows, old["damage"]), "counts": dict(diagnostics)}


def integrate(q, receipts):
    if len(receipts) != 2:
        raise ValueError("require both final encounters")
    left, right = [v["mass"] for v in receipts]
    shared = sum(min(left[k], right[k]) for k in sorted(left.keys() & right.keys()))

    def strongest(field, other=None):
        return max(q[field], mean(v[other or field] for v in receipts))

    # Maxima protect against stacking duplicate evidence within an axis.
    # Keep C and all style bonuses fixed for this intervention.
    return payout(
        {
            **q,
            "output": strongest("output"),
            "engine": strongest("engine"),
            "realization": max(q["realization"], shared),
            "reuse": strongest("reuse"),
        },
        strongest("synergy", "repeat"),
    )


class Joy17RewardModel(Joy16RewardModel):
    version = "JoyRM/17"

    def evaluate(self, game):
        r = super().evaluate(game)
        if game["won"]:
            receipts = [
                receipt(b, f)
                for b, f in zip(game["bosses"].values(), r["mechanisms"], strict=True)
            ]
            q = integrate(r["rule16"], receipts)
            r.update(receipts=receipts, rule17=q, joy=q["joy"], reward=q["reward"])
        return r
