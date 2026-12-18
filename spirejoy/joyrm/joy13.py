"""Independent terminal rule program. Keep the previous receipts for audit only."""

from collections import Counter, defaultdict
from math import sqrt
from statistics import mean

from joyrm.cadence import CadenceRewardModel
from joyrm.realized import timeline
from mesh_loop import inspect
from v9_score import raw

STYLES = ("strength", "burst", "exhaust_cycle", "sly_cycle", "poison", "shiv")


def payment(output, engine, realization, conversion, reuse, styles):
    if set(styles) != set(STYLES) or not all(
        0 <= x <= 1
        for x in (output, engine, realization, conversion, reuse, *styles.values())
    ):
        raise ValueError("invalid terminal inputs")
    p = 0.45 * output + 0.30 * engine + 0.25 * realization
    general = 0.50 * p + 0.25 * conversion + 0.25 * reuse
    bonus = 0.15 * max(styles.values())
    j = min(1.0, general + bonus)
    return {
        "P": p,
        "general": general,
        "bonus": bonus,
        "joy": j,
        "reward": 0.1 + 0.9 * j * j,
    }


def strength_delta(b, grants):
    """Conservative observed uplift only. Exact counterfactual damage is unavailable."""
    _events, plays = timeline(b)
    supported = {(x["play"], x["hit"]): x for x in grants["hits"]}
    prior = defaultdict(list)
    result = {}
    for i, p in plays.items():
        for offset, (j, a) in enumerate(p.events["hit"]):
            if not a[4] or a[5][0] != "self" or p.generated:
                continue
            key = (
                p.uid,
                p.key,
                a[1],
                offset,
                tuple(sorted((k, n) for k, _, n in a[5][2])),
            )
            now = b["strength"][i]
            raw_hit = a[5][1]
            if row := supported.get((i, j)):
                # Same instance, target, hit number and observed enemy modifiers.
                # The lower of three estimates bounds credit for a changed hit.
                estimates = [
                    min(now - old, raw_hit - base, row["amount"], row["damage"])
                    for old, base in prior[key]
                    if old < now and raw_hit > base
                ]
                if estimates:
                    result[j] = min(estimates)
            prior[key].append((now, raw_hit))
    return result


def evidence(b, total, grants, delayed, window, catalog):
    if not all(k in b for k in ("zones", "buckets", "original", "observed")):
        raise ValueError("JoyRM 13 requires per-event zone and identity observations")
    audit = inspect(b)
    events, plays = timeline(b)
    lo, n = b["original"]
    orig = range(lo, lo + n)
    graph = raw(b, k=max(t for _, (t, *_) in events), detail=True)
    by_uid = {
        a[1]: a[2]
        for _, (_, _, _, a) in events
        if a[0] in ("play", "draw", "discard", "gen", "burn")
    }
    # Only the generated object type matters. Picking any particular provider is free.
    blades = {a[1] for _, (_, _, _, a) in events if a[:1] == ["gen"] and a[2] == "SHIV"}
    native = {u for u, k in by_uid.items() if "on_discard" in catalog.get(k, [[]])[0]}
    active_burn = {}
    opportunities = []
    coheld = set()
    granted = set()
    for i, t, z in b["zones"]:
        if not t or i >= len(events):
            continue
        hand = set(z[0])
        new = set(b["observed"][i][1])
        available = new | native
        granted.update(new)
        if not z[3]:
            opportunities.append(
                [i, t, len(hand), len(hand & native), len(hand & (new - native))]
            )
        coheld.update((t, u) for u in hand & available)
    discarded = {}
    for i, p in plays.items():
        for j, a in p.events["burn"]:
            if a[1] != p.uid and a[1] in orig:
                active_burn.setdefault(a[1], j)
        for j, a in p.events["discard"]:
            if a[1] != p.uid:
                discarded[j] = (
                    p.turn,
                    a[1],
                    a[1] in (native | set(b["observed"][j][1])),
                )
    autos = {
        i
        for i, p in plays.items()
        if p.auto
        and p.source is not None
        and p.uid in native | set(b["observed"][i][1])
    }
    strength = strength_delta(b, grants)
    fast = {x["play"] for x in window["rapid"]}
    paths = {}
    for i, p in plays.items():
        path = {i}
        for q in graph["parents"][i]:
            if q in paths and plays[q].turn == p.turn and plays[q].uid != p.uid:
                path.update(paths[q])
        paths[i] = path

    channels = Counter()
    when = defaultdict(set)
    turns = Counter()
    paid = set()
    linked = block = spent = visible = 0
    allocated = set()
    used_blades = set()
    shiv_hits = 0
    auto_hits = 0
    burn_hits = 0

    # Split a hit across its evidenced mechanisms. No overlapping damage shares.
    def post(tags, amount, t):
        for tag in sorted(tags):
            channels[tag] += amount / len(tags)
            when[tag].add(t)

    for j, i, value in graph["ledger"]:
        if i not in paths:
            continue
        t, _, _, a = events[j][1]
        path = paths[i]
        paid.update(path)
        if a[0] == "incoming":
            spent += value
            if len(path) > 1:
                block += value
            continue
        if a[0] != "hit" or t != plays[i].turn or a[5][0] != "self":
            continue
        if j in allocated:
            raise ValueError("duplicate hit")
        allocated.add(j)
        visible += value
        turns[t] += value
        tags = set()
        if len(path) > 1:
            linked += value
        if path & autos:
            tags.add("discard")
            auto_hits += value
        if plays[i].uid in blades:
            used_blades.add(plays[i].uid)
            tags.add("blade")
            shiv_hits += value
        if path & fast:
            tags.add("reuse")
        if any(
            k < j and k in active_burn.values()
            for q in path
            for k, _ in plays[q].events["burn"]
        ):
            tags.add("exhaust")
            burn_hits += value
        if any(
            a0[1] == "Juggernaut"
            and k < j
            and any(ix < k for ix, _ in plays[i].events["block"])
            for k, a0 in plays[i].events["flash"]
        ):
            tags.add("guard")
        if extra := strength.get(j, 0):
            post({"strength"}, extra, t)
            value -= extra
        if value and tags:
            post(tags, value, t)
    poison = 0
    for row in delayed["packets"]:
        if row["index"] in allocated:
            raise ValueError("overlapping direct and delayed hit")
        allocated.add(row["index"])
        value = row["supported"]
        visible += value
        if len(row["sources"]) >= 2:
            linked += value
        if row["kind"] == "Poison":
            poison += value
            post({"poison"}, value, row["turn"])
    if (
        visible > total
        or linked > total
        or channels.total() > total + 1e-6
        or block > spent
    ):
        raise ValueError("impossible damage ledger")
    # Character-independent core reuse includes support plays leading to real outcomes.
    repeated = fast & paid
    ratio = len(repeated) / max(1, len(paid))
    breadth = len({plays[i].turn for i in repeated})
    reuse = sqrt(min(1, 4 * ratio) * min(1, breadth / 2))
    conversion = sqrt(
        (linked + min(block, 0.5 * total)) / (total + min(spent, 0.5 * total))
    )
    # After half of the distinct active burns, inspect actual original draws and
    # require a second paid play split by a draw, even for utility components.
    cutoff = (
        sorted(active_burn.values())[(len(active_burn) - 1) // 2]
        if active_burn
        else len(events)
    )
    returns = [x for x in window["rapid"] if x["uid"] in orig and x["first"] > cutoff]
    seen = {}
    drawn = used = 0
    for i, (t, _, _, a) in events:
        if (
            i <= cutoff
            or a[0] not in ("draw", "play", "burn", "gen", "discard")
            or a[1] not in orig
        ):
            continue
        if a[0] == "draw":
            seen[a[1]] = i
            drawn += 1
            continue
        if a[0] == "discard" and any(
            q in autos and plays[q].uid == a[1] and plays[q].turn == t and q > i
            for q in paid
        ):
            continue
        if seen.pop(a[1], None) is not None and i in paid:
            used += 1
    compression = len(active_burn) / n
    repeat_rate = min(1, len(returns) / 3)
    cycle = (compression * used / max(1, drawn) * repeat_rate) ** (1 / 3)
    # Conversion along an exhaust chain before compression can be a second path.
    exhaust = max(cycle, sqrt(compression * burn_hits / total))
    supported = autos & paid
    offered = sum(x[2] for x in discarded.values())
    sly = (
        (
            min(1, len(supported) / 3)
            * len(supported)
            / max(1, len(discarded))
            * auto_hits
            / total
        )
        ** (1 / 3)
        if supported
        else 0.0
    )
    blade = sqrt(shiv_hits / total * len(used_blades) / max(1, len(blades)))
    styles = {
        "strength": sqrt(sum(strength.values()) / total),
        "burst": max(turns.values(), default=0) / total,
        "exhaust_cycle": exhaust,
        "sly_cycle": sly,
        "poison": sqrt(poison / total),
        "shiv": blade,
    }
    mass = {tag: v / total for tag, v in channels.items()}
    return {
        "mass": mass,
        "output": sqrt(sum(v * v for v in mass.values())),
        "engine": sqrt(sum(v * min(1, len(when[k]) / 2) for k, v in mass.items())),
        "conversion": conversion,
        "reuse": reuse,
        "styles": styles,
        "damage": total,
        "attributed": visible,
        "linked": linked,
        "used_block": block,
        "strength_uplift": sum(strength.values()),
        "supported_hits": len(grants["hits"]),
        "active": len(active_burn),
        "original": n,
        "last": audit["last"]["parts"][:3],
        "draws_after": drawn,
        "used_after": used,
        "replayed_after": len(returns),
        "compression_score": cycle,
        "tokens": [len(blades), len(used_blades), shiv_hits],
        "poison_paid": poison,
        "sly": {
            "discarded": len(discarded),
            "eligible": offered,
            "native": len(autos) - sum(plays[i].uid in granted - native for i in autos),
            "acquired": sum(plays[i].uid in granted - native for i in autos),
            "paid": len(supported),
            "linked": auto_hits,
            "available": len(coheld),
            "snapshots": opportunities,
        },
    }


def combine(fights):
    if len(fights) != 2:
        raise ValueError("need both boss fights")
    a, b = [f["mass"] for f in fights]
    stable = sum(min(a[k], b[k]) for k in sorted(a.keys() & b.keys()))
    x = {
        k: mean(f[k] for f in fights)
        for k in ("output", "engine", "conversion", "reuse")
    }
    styles = {k: mean(f["styles"][k] for f in fights) for k in STYLES}
    return dict(
        x,
        realization=stable,
        styles=styles,
        **payment(**x, realization=stable, styles=styles),
    )


class Joy13RewardModel(CadenceRewardModel):
    version = "JoyRM/13"

    def evaluate(self, game):
        r = super().evaluate(game)
        if not game.get("won"):
            return r
        bills = [
            evidence(b, f["effective_damage"], g, d, w, self.catalog)
            for b, f, g, d, w in zip(
                game["bosses"].values(),
                r["fights"],
                r["growth_flow"],
                r["delayed"],
                r["rhythm"],
                strict=True,
            )
        ]
        result = combine(bills)
        r.update(
            previous_reward=r["reward"],
            previous_joy=r["joy"],
            mechanisms=bills,
            rule13=result,
            joy=result["joy"],
            reward=result["reward"],
        )
        return r
