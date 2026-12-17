"""Matched starts, frozen endpoints and an audit of deferred effects."""

import json
from collections import Counter
from pathlib import Path

from cascade_fit import validated
from cascade_probe import policies
from cascade_reward import KNOTS, Cascade, observe, transfers
from cascade_transfer import inspect as check_transfer
from cascade_trial import DEV, POLICIES, ROOT, actors, validate_split
from compass_fit import check_pairs
from compass_report import incidence
from effect_rules import load_vocab
from match_report import cluster, high_turnover
from pulse_reward import REFERENCE
from replica_probe import BLOCKS
from soft_fit import check
from switch_report import deltas
from switch_reward import normalize, shares
from tempo_report import AXES, evaluate
from v9_collect import ACTOR, ROLES, digest
from v9_score import finish_play, raw
from vector_report import games

EXTRA = (
    "cascade_score",
    "cascade_max",
    "cascade_return",
    "overtakes",
    "multiple",
    "reuse",
    "unresolved",
)


def deferred(boss):
    """Count status applications by a refreshed play, without implying causality."""
    events = boss["events"]
    graph = raw(boss, k=max(1, max(row[0] for _, row in events)), detail=True)
    links, renewed = transfers(events, graph)
    damage = set()
    for i, node, _ in graph["ledger"]:
        if events[i][1][3][0] == "hit" and events[node][1][0] == events[i][1][0]:
            damage.update(links[node])
    active = []
    candidates = set()
    last_external = -1
    amounts = Counter()
    for i, (_, _, _, e) in events:
        if e[0] == "play":
            active.append(i)
        elif e[0] == "finish":
            finish_play(active, graph["nodes"], e[1])
        elif (
            e[0] == "power"
            and not e[3]
            and e[2] > 0
            and active
            and active[-1] in renewed
        ):
            candidates.add(active[-1])
        elif e[0] == "hit" and (not e[4] or not active):
            n = max(0, e[2] - max(0, e[3]))
            if n:
                last_external = i
                amounts["outside"] += n
    # Temporal overlap only. Power events carry no recipient UID.
    amounts.update(
        enemy_power=len(candidates),
        no_path=len(candidates - damage),
        later=sum(i < last_external for i in candidates - damage),
    )
    return amounts


def continuity(game, vocab):
    """Lower of two effective damage shares, by exact card type and role."""
    early = {
        vocab[opts[a][1]][1]
        for act, _, opts, a, _ in game["picks"]
        if act == 1 and opts[a][0] == 17
    }
    first, second = map(shares, game["bosses"].values())
    data = {}
    for key, u, v in zip(("supply", "output"), first, second, strict=True):
        both = u & v
        peak = max(both.values(), default=0.0)
        early_peak = max((both[k] for k in early), default=0.0)
        data[key] = {
            "peak": peak,
            "early_peak": early_peak,
            "early_recurring": int(early_peak > 0),
            "early_types": len(early),
            "matches": len(early & set(both)),
        }
    return data


def supplement(role, path, rows, meta, *, starts=DEV):
    rule = Cascade(role)
    vocab = load_vocab()
    carried = {k: Counter() for k in ("supply", "output")}
    counts = Counter()
    rec = Counter()
    stats = Counter()
    for g, r in zip(games(path, role, starts), rows, strict=True):
        events = incidence(g)
        counts.update(events)
        rec.update(events.keys())
        raw_value, facts = observe(g)
        facts = Counter(facts)
        if r["win"]:
            for kind, c in continuity(g, vocab).items():
                carried[kind].update(c)
            for b in g["bosses"].values():
                facts.update(deferred(b))
        stats.update(facts)
        c = normalize(raw_value, rule.q)
        q = max(r["J"], c)
        r.update(
            cascade_score=c,
            cascade_max=q,
            cascade_return=0.2 * r["win"] + 0.8 * q,
            overtakes=int(c > r["J"]),
            multiple=int(facts["multiple"] > 0),
            reuse=int(facts["reuse"] > 0),
            unresolved=int(facts["no_path"] > 0),
        )
        if (
            not 0 <= facts["linked"] + facts["outside"] <= facts["enemy_loss"]
            or not 0 <= q <= r["win"]
        ):
            raise ValueError("inconsistent event attribution")
    meta["recycling"] = {"wins": dict(rec), "events": dict(counts)}
    meta["cascade"] = dict(stats)
    meta["continuity"] = carried
    for k in EXTRA:
        total = sum(r[k] for r in rows)
        meta["per_start"][k] = total / len(rows)
        if meta["wins"]:
            meta["win_means"][k] = total / meta["wins"]


def report():
    validate_split()
    refs = check_pairs()
    training = {"win": refs["win"], "compass": refs["rules"], "cascade": validated()}
    if any(d["training"] != training["win"]["training"] for d in training.values()):
        raise ValueError("different training inputs")
    probe = json.loads((ROOT / "probe.json").read_text())
    if probe["actors"] != {k: digest(p) for k, p in policies().items()} or probe[
        "inputs"
    ] != [digest(ROOT / f"answers{i}.json") for i in range(len(BLOCKS))]:
        raise ValueError("different probe inputs")
    evidence = json.loads((ROOT / "evidence.json").read_text())
    if evidence["replay"] != training["cascade"]["training"][
        "sample_sha256"
    ] or evidence["hashes"] != {
        k: training[k]["actors"][2] for k in ("win", "cascade")
    }:
        raise ValueError("different evidence")
    out = {
        "evidence": evidence,
        "transfer": check_transfer(),
        "training": training,
        "panel": [DEV.start, DEV.stop - 1],
        "collector": digest(ACTOR),
        "calibration": digest(REFERENCE),
        "cascade": digest(KNOTS),
        "actors": {},
        "roles": {},
        "probe": probe,
        "pairs": {},
    }
    community = json.loads(Path("results/cover.json").read_text())
    rows = {k: {} for k in POLICIES}
    for arm in POLICIES:
        path = ROOT / ("eval-" + arm)
        files = actors(arm)
        check(path, files, DEV, "eval")
        out["actors"][arm] = [digest(p) for p in files]
        for role in ROLES:
            stats = out["roles"].setdefault(
                role,
                {"community": community["roles"][role]["community"], "policies": {}},
            )
            rows[arm][role], meta = evaluate(role, path, starts=DEV)
            supplement(role, path, rows[arm][role], meta)
            stats["policies"][arm] = meta
    for a, b in [
        ("win", "compass"),
        *((k, "cascade") for k in POLICIES if k != "cascade"),
    ]:
        out["pairs"][b + "_vs_" + a] = {
            "pooled": cluster(rows[a], rows[b]),
            "per_start": deltas(rows[a], rows[b], (*AXES, *EXTRA)),
            **{role: high_turnover(rows[a][role], rows[b][role]) for role in ROLES},
        }
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
