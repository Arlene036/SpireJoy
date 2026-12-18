"""JoyRM 2. Match each possible permanent engine to witnessed resource transfers.

These tests are intentionally conservative. A receipt records event indices so
that a reader can inspect the actual evidence, including observational proxies.
"""

from collections import defaultdict
from dataclasses import dataclass, field

from joyrm import RewardModel, structure

# These are simulator event names, not card identifiers.
INSTALL = {
    "skill_reuse": {"MasterPlanner"},
    "draw_trigger": {"CorrosiveWave"},
    "repeat_plays": {"Afterimage"},
    "burn_engine": {"DarkEmbrace", "FeelNoPain"},
    "scaling_hits": {"Strength"},
    "attack_chain": {"Juggling"},
    "tokens": {"Accuracy"},
    "hit_trigger": {"Envenom"},
    "guard_engine": {"Juggernaut", "Barricade"},
}


@dataclass
class Play:
    i: int
    turn: int
    uid: int
    key: str
    auto: bool
    cost: int
    end: int = -1
    source: int | None = None
    funds: set = field(default_factory=set)
    generated: bool = False
    events: dict = field(default_factory=lambda: defaultdict(list))

    def seen(self, tag, after=-1):
        return any(j > after for j, _ in self.events[tag])

    def drawn(self):
        return any(not e[3] for _, e in self.events["draw"])

    def outcome(self):
        return (
            self.seen("hit") or self.drawn() or self.seen("gain") or self.seen("block")
        )


def timeline(boss):
    from v9_score import Lots

    seq = boss["events"]
    plays = {}
    made = set()
    energy = Lots()
    payers = set()
    stack = []
    discarded = {}
    spent = 0
    last = None
    enemy = False
    for i, (turn, en, _, a) in seq:
        if turn != last:
            energy = Lots()
            payers.clear()
            spent = 0
            discarded.clear()
            last = turn
            enemy = False
        tag = a[0]
        if tag == "gen":
            made.add(a[1])
        if tag == "enemy":
            enemy = True
        if not turn or enemy:
            continue
        node = stack[-1] if stack else None
        if tag == "play":
            # A start event often reports zero even when Spend immediately precedes it.
            play = Play(
                i, turn, *a[1:4], max(a[4] if len(a) > 4 else 0, 0 if a[3] else spent)
            )
            play.generated = play.uid in made
            if play.auto:
                play.source = discarded.pop(play.uid, None)
            else:
                spent = 0
                play.funds = payers.copy()
                payers.clear()
            plays[i] = play
            stack.append(play)
            continue
        if tag == "finish":
            if not stack or node.uid != a[1]:
                raise ValueError("unmatched play in terminal evidence")
            stack.pop().end = i
            continue
        if tag == "gain":
            energy.gain(a[1], en, node.i if node else None)
        elif tag == "spend":
            spent += a[1]
            payers.update(p for p, _ in energy.use(a[1], en))
        elif tag == "potion":
            spent = 0
            payers.clear()
        elif tag in ("burn", "draw", "gen"):
            discarded.pop(a[1], None)
        elif tag == "discard":
            discarded[a[1]] = node.i if node else None
        if not node:
            continue
        if tag == "hit" and (not a[4] or a[2] <= max(0, a[3])):
            continue
        if tag in ("block", "gain") and a[1] <= 0:
            continue
        node.events[tag].append((i, a))
    if stack:
        raise ValueError("unfinished action in terminal evidence")
    return seq, plays


def candidates(cards, recipes):
    """Expose all eligible anchors so a never-used anchor cannot win by ID order."""
    for family, recipe in recipes.items():
        role = next(iter(recipe))
        for key in sorted({k for k, tags in cards if role in tags}):
            rows = [(k, tags if k == key else tags - {role}) for k, tags in cards]
            yield family, structure(rows, {family: recipe})[family]


def witness(family, p, trace):
    """Return event-indexed, per-fight evidence for a single structural candidate."""
    if not p["score"]:
        return []
    seq, plays = trace
    anchor = p["anchor"]
    partners = p["partners"]
    permanent = [a for a in plays.values() if not a.generated]
    cores = [a for a in permanent if a.key == anchor]
    if not cores:
        return []
    proofs = []
    seen = set()

    def record(kind, core, support, result=None, *extra):
        result = result or support
        if result.i in seen:
            return
        seen.add(result.i)
        proofs.append(
            {
                "kind": kind,
                "turn": result.turn,
                "anchor_play": core.i,
                "partner": support.key,
                "partner_play": support.i,
                "result_play": result.i,
                "additional_plays": list(extra),
            }
        )

    if family == "discard_returns":
        for core in cores:
            parent = plays.get(core.source)
            if (
                not parent
                or parent.generated
                or parent.key not in partners["discard"]
                or not core.outcome()
            ):
                continue
            draw = next(
                (
                    b
                    for b in permanent
                    if b.turn == core.turn and b.key in partners["draw"] and b.drawn()
                ),
                None,
            )
            if draw:
                record("discard_auto", core, parent, core, draw.i)
        return proofs
    if family == "turnover":
        by_id = {a.i: a for a in cores if a.seen("gain")}
        for use in permanent:
            if (
                use.key not in partners["spender"]
                or not use.seen("hit")
                or not use.cost
            ):
                continue
            core = next((by_id[i] for i in sorted(use.funds) if i in by_id), None)
            draw = next(
                (
                    b
                    for b in permanent
                    if b.turn == use.turn
                    and b.key in partners["draw"]
                    and b.drawn()
                    and b.i < use.i
                ),
                None,
            )
            if core and draw:
                record("paid_hit", core, use, use, draw.i)
        return proofs
    installs = [
        (i, a, e[1])
        for a in cores
        for i, e in a.events["power"]
        if e[2] > 0 and e[3] and e[1] in INSTALL[family]
    ]
    if not installs:
        return []
    _, core, status = min(installs, key=lambda x: x[0])
    after = [a for a in permanent if a.i > core.end]

    def role(r):
        return [a for a in after if a.key in partners[r]]

    def draw_on(turn):
        return next((x for x in role("draw") if x.turn == turn and x.drawn()), None)

    if family == "scaling_hits":
        for a in role("multihit"):
            if len(a.events["hit"]) >= 2:
                record("post_strength_hits", core, a)
    elif family == "guard_engine":
        for a in role("guard"):
            for j, _ in a.events["block"]:
                if status == "Juggernaut":
                    if any(
                        q > j and f[1] == status and a.seen("hit", q)
                        for q, f in a.events["flash"]
                    ):
                        record("guard_flash_hit", core, a)
                else:
                    # Carry is an observational proxy. Demand a positive minimum
                    # through the enemy move, and actual use next enemy phase.
                    floor = seq[j][1][2]
                    moved = False
                    for _, (t, _, shield, e) in seq[j + 1 :]:
                        if t > a.turn + 1 or floor <= 0:
                            break
                        if t == a.turn and e[0] == "enemy":
                            moved = True
                        if (
                            t == a.turn + 1
                            and moved
                            and e[0] == "incoming"
                            and e[1] > 0
                        ):
                            record("guard_carry_spent", core, a)
                            break
                        floor = min(floor, shield)
    elif family == "burn_engine":
        for a in role("burn"):
            for i, e in a.events["burn"]:
                if e[1] == a.uid:
                    continue
                if status == "DarkEmbrace" and any(
                    j > i and not d[3] for j, d in a.events["draw"]
                ):
                    record("burn_refill", core, a)
                if status == "FeelNoPain" and a.seen("block", i):
                    record("burn_guard", core, a)
    elif family == "tokens":
        for a in role("token"):
            for i, e in a.events["gen"]:
                if e[4]:
                    for b in plays.values():
                        if b.i > i and b.uid == e[1] and b.generated and b.seen("hit"):
                            record("made_hit", core, a, b)
    elif family == "hit_trigger":
        for a in role("rapid_attack|token"):
            spawned = {e[1] for _, e in a.events["gen"] if e[4]}
            for b in [a] + [
                b
                for b in plays.values()
                if b.i > a.i and b.uid in spawned and b.generated
            ]:
                if any(
                    i > j and not e[3] and e[2] > 0
                    for j, _ in b.events["hit"]
                    for i, e in b.events["power"]
                ):
                    record("hit_debuff", core, a, b)
    elif family == "draw_trigger":
        for a in role("draw"):
            if any(
                i > j and not e[3] and e[2] > 0
                for j, d in a.events["draw"]
                if not d[3]
                for i, e in a.events["power"]
            ):
                record("draw_debuff", core, a)
    elif family == "repeat_plays":
        for a in role("free"):
            draw = draw_on(a.turn)
            if not draw or a.cost != 0 or a.end + 1 >= len(seq):
                continue
            t, _, _, e = seq[a.end + 1][1]
            if t == a.turn and e[0] == "block" and e[1] > 0:
                record("free_then_guard", core, a, a, draw.i)
    elif family == "skill_reuse":
        sources = {a.i: a for a in role("discard")}
        for a in role("skill"):
            provider = sources.get(a.source)
            draw = draw_on(a.turn)
            gain = next(
                (x for x in role("energy") if x.seen("gain") and x.turn == a.turn), None
            )
            if provider and gain and draw and a.outcome():
                record("funded_skill_auto", core, provider, a, draw.i, gain.i)
    elif family == "attack_chain":
        for a in role("rapid_attack"):
            draw = draw_on(a.turn)
            if not draw or not any(e[1] == status for _, e in a.events["flash"]):
                continue
            for b in plays.values():
                if (
                    b.key == a.key
                    and b.i > a.end
                    and b.turn == a.turn
                    and b.seen("hit")
                ):
                    record("flashed_repeat", core, a, b, draw.i)
    return proofs


class RealizedRewardModel(RewardModel):
    """The potential grade is never paid without corresponding execution evidence."""

    version = "JoyRM/2"

    def evaluate(self, game):
        receipt = super().evaluate(game)
        receipt["version"] = self.version
        if "won" not in game:
            return receipt
        rows = []
        for entry in game["deck"]:
            key, up = (entry, False) if isinstance(entry, str) else entry
            rows.append((key, frozenset(self.catalog[key][int(up)])))
        rows.sort(key=lambda r: (r[0], sorted(r[1])))
        traces = [timeline(f) for f in game.get("bosses", {}).values()]
        paid = []
        for kind, p in candidates(rows, self.recipes):
            evidence = [witness(kind, p, f) for f in traces]
            factors = [0 if not v else 0.75 if len(v) == 1 else 1.0 for v in evidence]
            gate = sum(factors) / len(factors) if factors else 0.0
            paid.append(
                {
                    "family": kind,
                    "anchor": p["anchor"],
                    "potential": p["score"],
                    "proofs": evidence,
                    "gate": gate,
                    "credit": p["score"] * gate,
                }
            )
        paid.sort(
            key=lambda p: (-p["credit"], -p["potential"], p["family"], p["anchor"])
        )
        actual = paid[0]["credit"] if paid else 0.0
        c = receipt["combat"]
        j = (actual + c) / 2 if c is not None else None
        receipt.update(
            realized=actual if traces else None,
            matches=paid,
            credited=paid[0]["family"] if actual else None,
            joy=j,
            reward=0.1 + 0.9 * j if game["won"] else 0.0,
        )
        return receipt
