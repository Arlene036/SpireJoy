"""JoyRM 16. Require named resource providers and measure repeated productive links."""

from collections import Counter, defaultdict
from math import sqrt
from statistics import mean

from joyrm.echo import source_index
from joyrm.joy13 import combine, strength_delta
from joyrm.joy14 import Joy14RewardModel
from joyrm.lineage import transfers
from joyrm.realized import timeline
from v9_score import raw


def credit(b, before, growth, delayed, rhythm, catalog):
    """Reconcile outcomes once per event. Snapshot times and IDs never enter the actor."""
    events, plays = timeline(b)
    graph = raw(b, k=max(t for _, (t, *_) in events), detail=True)
    providers, _, provenance = transfers(b, graph)
    lo, n = b["original"]
    originals = range(lo, lo + n)
    external = {}

    fast = {x["play"] for x in rhythm["rapid"]}
    blades = {a[1] for _, (_, _, _, a) in events if a[0] == "gen" and a[2] == "SHIV"}
    # Consecutive generated instances may come from a previously installed power.
    sources = source_index(plays, catalog)
    passive = {}
    prior = None
    for j, (t, _, _, a) in events:
        if a[0] == "gen" and a[4] and a[3] == "hand" and prior and prior[0] == t:
            passive[a[1]] = prior[1]
            continue
        prior = None
        if (
            a[0] == "flash"
            and a[2] == "self"
            and b["observed"][j][0] == "self"
            and (origin := sources.get(a[1]))
            and origin.end < j
            and origin.turn < t
        ):
            prior = (t, origin.i)
    auto = set()
    burns = {}
    ancestors = {}
    depth = {}
    for i, p in plays.items():
        if (
            p.auto
            and p.source is not None
            and (
                "on_discard" in catalog.get(p.key, [[]])[0]
                or p.uid in b["observed"][i][1]
            )
        ):
            auto.add(i)
        burns[i] = [
            j
            for j, a in p.events["burn"]
            if a[1] != p.uid and a[1] in range(lo, lo + n)
        ]
        valid = [
            q
            for kind, q in providers[i]
            if kind == "play"
            and q in ancestors
            and plays[q].turn == p.turn
            and plays[q].uid != p.uid
        ]
        external[i] = {
            (kind, uid)
            for kind, uid in providers[i]
            if kind in {"power", "relic", "power_group"}
        }
        for q in valid:
            external[i].update(external[q])
        ancestors[i] = {i}.union(*(ancestors[q] for q in valid))
        depth[i] = max((1 + depth[q] for q in valid), default=0)
    measured = strength_delta(b, growth)
    supported = {h["hit"]: h for h in growth["hits"]}
    sinks = []
    ids = set()
    absorbed = Counter()
    total = before["damage"]

    # A resource provider must reach output on different turns to count as
    # recurrent. Do not merge two unrelated roots of a delayed packet.
    routes = []

    def settle(j, kind, t, sources, amount, i=None):
        # Incoming damage may consume several earlier, disjoint block grants.
        key = (j, sources[0]) if kind == "block" else (j, None)
        if kind == "block":
            absorbed[j] += amount
            if absorbed[j] > events[j][1][-1][1]:
                raise ValueError("overallocated block")
        if key in ids or amount <= 0:
            raise ValueError("repeated or empty outcome")
        ids.add(key)
        path = set().union(*(ancestors[q] for q in sources))
        triggers = path & auto
        burn = any(k < j for q in path for k in burns[q])
        multi = any(depth[q] >= 2 for q in sources)
        blade = i is not None and plays[i].uid in blades
        # A generated attack and its creator alone do not prove amplification.
        installed = i is not None and plays[i].uid in passive
        chain = installed or (len(path) > 1 and (not blade or multi))
        ext = set().union(*(external[q] for q in sources))
        chain = chain or bool(ext)
        if kind != "block":
            upstream = set()
            for q in sources:
                origin = plays[q].uid
                candidates = {
                    ("card", plays[r].uid)
                    for r in ancestors[q]
                    if plays[r].uid in originals
                }
                candidates.update(
                    ("card" if typ == "power" else typ, uid)
                    for typ, uid in external[q]
                    if typ != "power_group"
                )
                if len(candidates) >= 2:
                    upstream.update(candidates - {("card", origin)})
            routes.append((t, amount, upstream))
        tags = set()
        if triggers:
            tags.add("discard")
        if burn:
            tags.add("exhaust")
        if path & fast:
            tags.add("reuse")
        if kind == "poison":
            tags.add("poison")
        if blade and (multi or installed):
            tags.add("blade")
        if i is not None and any(
            a[1] == "Juggernaut"
            and k < j
            and any(x < k for x, _ in plays[i].events["block"])
            for k, a in plays[i].events["flash"]
        ):
            tags.add("guard")
        if not tags and multi:
            tags.add("relay")
        matched = measured.get(j, 0)
        assisted = 0
        if not matched and j in supported:
            # Discounted evidence of exposure, never recorded as measured uplift.
            assisted = 0.5 * min(amount, supported[j]["amount"])
        if matched + assisted > amount:
            raise ValueError("strength exceeds hit")
        sinks.append((j, kind, t, amount, path, tags, chain, matched, assisted))

    # One play may grant several lots, all consumed by the same incoming event.
    blocks = Counter()
    for j, i, amount in graph["ledger"]:
        if i not in plays:
            continue
        t, _, _, a = events[j][1]
        if a[0] == "incoming":
            blocks[j, i] += amount
        elif a[0] == "hit" and t == plays[i].turn and a[5][0] == "self":
            settle(j, "direct", t, [i], amount, i)
    for (j, i), value in blocks.items():
        settle(j, "block", events[j][1][0], [i], value)
    for row in delayed["packets"]:
        parents = set(row["sources"].values())
        if parents and row["supported"]:
            settle(
                row["index"],
                "poison" if row["kind"] == "Poison" else "delayed",
                row["turn"],
                parents,
                row["supported"],
            )

    block = sum(amount for _, kind, _, amount, *_ in sinks if kind == "block")
    # Bound the total influence of block and allocate that budget proportionally.
    scale = min(1, 0.5 * total / block) if block else 0
    budget = total + scale * block
    paid = set()
    mass = Counter()
    support = Counter()
    when = defaultdict(set)
    kinds = Counter()
    chain_damage = Counter()
    impact = 0
    auto_kinds = Counter()
    via = set()
    assisted = 0

    def post(tag, t, x):
        if x > 0:
            mass[tag] += x
            when[tag].add(t)

    for j, kind, t, amt, path, tags, chain, match, estimate in sinks:
        kinds[kind] += amt
        paid.update(path)
        value = amt * scale if kind == "block" else amt
        if chain:
            impact += value
            if kind == "direct":
                chain_damage[t] += value
        if "discard" in tags:
            auto_kinds[kind] += amt
            if not any(j == k for q in path & auto for k, _ in plays[q].events["hit"]):
                via.update(path & auto)
        assisted += estimate
        growth_credit = match + estimate
        post("strength", t, growth_credit)
        # The main output axis only includes damage. Used block goes to C and styles.
        for tag in sorted(tags):
            support[tag] += value / len(tags)
            if kind != "block":
                post(tag, t, (value - growth_credit) / len(tags))
    if (
        kinds.total() - block != before["attributed"]
        or mass.total() > total + 1e-7
        or impact > budget + 1e-7
    ):
        raise ValueError("unreconciled resource sinks")
    hits = auto & paid
    if len(hits) > before["sly"]["eligible"]:
        raise ValueError("more credited triggers than eligible discards")
    shares = {k: v / total for k, v in mass.items()}
    power = sum(measured.values()) + assisted
    # Every extra point in a resource path must reach a real sink. No waste credit.
    auto_rate = len(hits) / max(1, before["sly"]["eligible"])
    link_peak = max(chain_damage.values(), default=0) / total
    styles = {
        "strength": sqrt(power / total),
        "burst": min(1, max(0, (link_peak - 0.25) / 0.50)),
        "exhaust_cycle": max(
            before["compression_score"],
            sqrt(before["active"] / n * support["exhaust"] / budget),
        ),
        "sly_cycle": sqrt(
            auto_rate * min(1, len(hits) / 3) * min(1, 4 * support["discard"] / budget)
        ),
        "shiv": sqrt(support["blade"] / budget),
        "poison": sqrt(support["poison"] / budget),
    }
    reached = defaultdict(set)
    for turn, _, parents in routes:
        for key in parents:
            reached[key].add(turn)
    multiple = {key for key, turns in reached.items() if len(turns) >= 2}
    joint = sum(amount for _, amount, parents in routes if parents & multiple)
    relic = sum(
        amount for _, amount, parents in routes if any(k == "relic" for k, _ in parents)
    )
    if not 0 <= joint <= total:
        raise ValueError("duplicate chain output")
    reused = {
        x["play"] for x in rhythm["rapid"] if x["first"] in paid and x["play"] in paid
    }
    reuse = sqrt(
        min(1, 4 * len(reused) / max(1, len(paid)))
        * min(1, len({plays[i].turn for i in reused}) / 2)
    )
    return dict(
        before,
        mass=shares,
        synergy=sqrt(joint / total),
        provenance=dict(provenance),
        recurring=len(multiple),
        joint_damage=joint,
        relic_damage=relic,
        styles=styles,
        output=sqrt(sum(v * v for v in shares.values())),
        engine=sqrt(sum(v * min(1, len(when[k]) / 2) for k, v in shares.items())),
        conversion=sqrt(impact / budget),
        reuse=reuse,
        flow={
            "block": block,
            "scale": scale,
            "budget": budget,
            "impact": impact,
            "support": dict(support),
            "automatic": dict(auto_kinds),
            "paid": len(hits),
            "via": len(via),
            "assisted": assisted,
            "peak": link_peak,
            "passive_hits": sum(
                plays[i].uid in passive and bool(plays[i].events["hit"]) for i in paid
            ),
            "outcomes": len(ids),
            "direct": kinds["direct"],
            "delayed": kinds["delayed"] + kinds["poison"],
        },
    )


def payout(q, synergy):
    p = (
        0.30 * q["output"]
        + 0.25 * q["engine"]
        + 0.25 * synergy
        + 0.20 * q["realization"]
    )
    general = 0.50 * p + 0.25 * q["conversion"] + 0.25 * q["reuse"]
    joy = min(1.0, general + q["bonus"])
    if not (0 <= synergy <= 1 and 0 <= p <= 1 and 0 <= joy <= 1):
        raise ValueError("unbounded terminal score")
    return dict(
        q, synergy=synergy, P=p, general=general, joy=joy, reward=0.10 + 0.90 * joy**2
    )


class Joy16RewardModel(Joy14RewardModel):
    version = "JoyRM/16"

    def evaluate(self, game):
        r = super().evaluate(game)
        if not game.get("won"):
            return r
        fs = [
            credit(b, f, g, d, w, self.catalog)
            for b, f, g, d, w in zip(
                game["bosses"].values(),
                r["mechanisms"],
                r["growth_flow"],
                r["delayed"],
                r["rhythm"],
                strict=True,
            )
        ]
        origin = combine(fs)
        q = payout(origin, mean(f["synergy"] for f in fs))
        r.update(
            previous_reward=r["reward"],
            previous_joy=r["joy"],
            mechanisms=fs,
            corrected14=origin,
            rule16=q,
            joy=q["joy"],
            reward=q["reward"],
        )
        return r
