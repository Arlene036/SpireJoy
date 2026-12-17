"""Use the next two streams on openings with any draft disagreement."""

import json

from delta_collect import ROOT, actors, verify
from horizon_collect import BINARY
from pulse_reward import Pulse
from v9_collect import ROLES, collect, read


def changed():
    payload = (
        (ROOT / "forks.html")
        .read_text()
        .split('id="data" type="application/json">')[1]
        .split("</script>")[0]
    )
    menus = json.loads(payload)
    audit = json.loads((ROOT / "audit.json").read_text())
    diff = [x for x in menus if x["pick"]["joint"] != x["pick"]["delta"]]
    for role in ROLES:
        expected = audit["roles"][role]
        if (
            sum(x["role"] == role for x in menus) != expected["counts"]["menus"]
            or sum(x["role"] == role for x in diff)
            != expected["policy_effects"]["delta"]["changed_vs_joint"]
        ):
            raise ValueError("inconsistent diagnostic panel")
    return diff


def run():
    verify()
    rows = changed()
    starts = sorted({x["seed"] for x in rows})
    b, c, d = actors()
    collect(ROOT / "confirm", [b, c], starts, "confirm", jobs=4, actor=BINARY, draft=d)
    return summarize(starts, rows)


def summarize(starts, rows):
    report = []
    total = 0
    for s in starts:
        for role in ROLES:
            name = f"{role}-{s}.gz"
            main, *old = read(ROOT / "train" / name)
            replay, *new = read(ROOT / "confirm" / name)
            if main != replay:
                raise ValueError("changed natural run")
            headers = [
                [i, act, r, a, n]
                for g in old
                for i, act, t, a, n in [g["fork"]]
                if t == 0
                for r in (4, 5)
            ]
            if sorted(headers) != sorted(g["fork"] for g in new):
                raise ValueError("changed roots or missing continuations")
            total += len(new)
            for x in rows:
                if x["role"] != role or x["seed"] != s:
                    continue
                (i,) = [
                    idx
                    for a, f, o, _, idx in main["picks"]
                    if a == x["act"]
                    and f == x["floor"]
                    and len(o) == len(x["options"])
                    and any(h[0] == idx for h in headers)
                ]
                rule = Pulse(role)
                entry = {"role": role, "floor": x["floor"], "act": x["act"]}
                for k in ("joint", "delta"):
                    opt = x["pick"][k]

                    def score(games, expected, i=i, opt=opt, rule=rule):
                        group = [
                            g
                            for g in games
                            if g["fork"][0] == i and g["fork"][3] == opt
                        ]
                        if len(group) != expected:
                            raise ValueError("incomplete repeated fork")
                        return {
                            "n": len(group),
                            "wins": sum(g["won"] for g in group),
                            "high": sum(
                                int(rule.target(g) >= rule.reference["cut"])
                                for g in group
                            ),
                        }

                    entry[k] = {"first": score(old, 4), "repeat": score(new, 2)}
                    for field, key in [("wins", "won"), ("high", "high")]:
                        if entry[k]["first"][field] != sum(
                            g[key] for g in x["branches"][opt]
                        ):
                            raise ValueError("mismatched review data")
                report.append(entry)
    if len(report) != len(rows):
        raise ValueError("incomplete disagreements")
    return {
        "new_branches": total,
        "openings_per_role": len(starts),
        "disagreements": report,
    }


if __name__ == "__main__":
    result = run()
    (ROOT / "confirmation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
