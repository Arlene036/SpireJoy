"""Held-out event diagnostics. No policy updates or game decisions are read here."""

from collections import Counter

from v9_score import raw


def category(b):
    return "weak" if b["boss"].endswith("_WEAK") else b["room"]


def fights(g):
    out = Counter()
    for b in g["bosses"].values():
        kind = category(b)
        out[kind] += 1
        out["won_" + kind] += int(b["cleared"])
        path = raw(b, 8, True)
        out["chain"] += int(path["link"] > 0)
        out["draw_effect"] += int(any(path["extra"]))
        out["discard_auto"] += int(path["stats"].get("discard_auto", 0) > 0)
        early = raw(b, 3, True)
        out["link_early"] += int(early["link"] > 0)
        out["extra_early"] += int(any(early["extra"]))
        out["clear_chain"] += int(b["cleared"] and early["link"] > 0)
        out["active_turns"] += max(row[1][0] for row in b["events"])
        out["elite_or_boss"] += int(kind in ("elite", "boss"))
        out["played_auto"] += sum(
            e[0] == "play" and e[3] for _, (_, _, _, e) in b["events"]
        )
        for _, (t, energy, _, e) in b["events"]:
            if e[0] == "enemy":
                out["turns"] += 1
                out["spare"] += int(energy > 0)
            if e[0] == "incoming":
                out["actual"] += e[1]
            if e[0] == "block":
                out["generated"] += e[1]
    return out


def facts(g):
    x = fights(g)
    n = max(1, len(g["bosses"]))
    return {
        "encounters": x,
        "elite_clear": int(x["won_elite"] > 0),
        "elite_reach": int(x["elite"] > 0),
        "boss_reach": int(x["boss"] > 0),
        "links3": x["link_early"] / n,
        "draws3": x["extra_early"] / n,
        "productive": x["clear_chain"] / n,
        "combat_length": x["active_turns"] / n,
        "removals": g["removals"],
    }


def conflict(g):
    for offer, kg in zip(g["picks"], g["kg"], strict=True):
        t, _, options, _, idx = offer
        if idx != kg[0] or len(options) != len(kg[-1]):
            raise ValueError("menu mismatch")
        raw, plus = (
            max(range(len(options)), key=s.__getitem__) for s in (kg[3], kg[-1])
        )
        if raw != plus:
            return {"at": idx, "act": t, "n": len(options), "raw": raw, "plus": plus}
    return None
