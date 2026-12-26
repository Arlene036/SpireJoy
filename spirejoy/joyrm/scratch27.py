"""Run-end scoring and milestone schedule. No input from the actor or its graph."""

from collections import Counter
from statistics import mean

from v9_score import raw


def fight(b, *, limit=8):
    """Require a witnessed resource transfer on a repeat before crediting reuse."""
    path = raw(b, k=limit, detail=True)
    damage = Counter()
    useful = set()
    for pos, play, amount in path["ledger"]:
        turn, _, _, event = b["events"][pos][1]
        if event[0] == "hit":
            damage[turn] += amount
        useful.add(play)
    repeated = set()
    seen = set()
    for i in sorted(useful):
        u = path["nodes"][i]
        if u in seen and any(path["nodes"][p] != u for p in path["parents"][i]):
            repeated.add(u)
        seen.add(u)
    peak = max(damage.values(), default=0)
    return {
        "burst": min(1.0, peak / 60),
        "chain": min(1.0, path["link"] / 3) if peak else 0.0,
        "flow": min(1.0, sum(path["extra"]) / 4) if peak else 0.0,
        "reuse": min(1.0, len(repeated) / 4) if peak else 0.0,
    }


def evaluate(g):
    fights = [v for _, v in sorted(g["bosses"].items(), key=lambda x: int(x[0]))]
    if any(type(b.get("cleared")) is not bool for b in fights):
        raise ValueError("missing combat boundary")
    if any(not b["cleared"] for b in fights[:-1]):
        raise ValueError("continued after a terminal battle")
    evidence = [fight(b) for b in fights]
    axes = {
        k: mean(s[k] for s in evidence) if evidence else 0.0
        for k in ("burst", "chain", "flow", "reuse")
    }
    joy = sum(c * axes[k] for c, k in zip((0.35, 0.30, 0.20, 0.15), axes, strict=True))
    return {
        "joy": joy,
        "axes": axes,
        "fights": len(fights),
        "cleared": sum(b["cleared"] for b in fights),
        "acts": len(
            {
                b["act"]
                for b in fights
                if b["cleared"] and b["room"] == "boss" and b["act"] < 3
            }
        ),
        "won": int(g["won"]),
    }


def stage(arm, step):
    if arm == "curriculum":
        return "fight" if step < 16 else "boss" if step < 32 else "joint"
    if arm in ("strict", "win"):
        return "joint" if arm == "strict" else "win"
    raise ValueError(arm)


def reward(x, phase):
    if phase == "win":
        return float(x["won"])
    short = min(1.0, x["cleared"] / 8)
    target = {
        "fight": short,
        "boss": 0.5 * short + 0.5 * x["acts"] / 2,
        "joint": x["won"],
    }[phase]
    return 0.5 * (x["joy"] + target)
