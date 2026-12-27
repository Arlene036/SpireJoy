"""Independently replay each win and expose the frozen Pulse decision beside JoyRM."""

import json
from collections import Counter
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g66_eval import file
from g66_play import TEST, settings
from g66_study import active
from joyrm.settled30 import evaluate
from pulse_reward import REFERENCE, Pulse, measure, norm_styles, raw_styles
from v8_collect import digest

ARMS = active()


def explain(actor, h, row):
    cmd, env = settings(actor, h, row["opening"], False)
    g = json.loads(execute(cmd, env).stdout)
    proxy = evaluate(g, full=True)
    if (
        not g["won"]
        or g["picks"] != row["picks"]
        or g["floor"] != row["floor"]
        or abs(row["complete_j"] - proxy["joy"]) > 1e-10
    ):
        raise ValueError("win replay mismatch")
    final = [b for b in g["bosses"].values() if b["act"] == 3 and b["room"] == "boss"]
    if len(final) != 2 or not all(b["cleared"] for b in final):
        raise ValueError("unverified finish")
    pulse = Pulse(h)
    x = measure({"won": True, "bosses": dict(enumerate(final))})
    score = pulse.score(x)
    if int(score >= pulse.reference["cut"]) != row["high"]:
        raise ValueError("win threshold drift")
    return {
        "actor": actor,
        "hero": h,
        "index": TEST.index(row["opening"]),
        "cards": len(g["deck"]),
        "draft_menus": len(g["picks"]),
        "proxy": proxy,
        "pulse": score,
        "threshold": pulse.reference["cut"],
        "passes": row["high"],
        "features": x,
        "styles": norm_styles(raw_styles(x), pulse.reference["knots"]),
        "final": [
            {
                "boss": b["boss"],
                "turns": b["turns"],
                "strength_peak": max(b["strength"], default=0),
                "played": Counter(
                    e[2] for _, (_, _, _, e) in b["events"] if e[0] == "play"
                ),
                "automatic": Counter(
                    e[2] for _, (_, _, _, e) in b["events"] if e[0] == "play" and e[3]
                ),
            }
            for b in final
        ],
    }


def main():
    out = {
        "source": digest(Path(__file__)),
        "thresholds": digest(REFERENCE),
        "files": {},
        "wins": [],
    }
    for actor in ARMS:
        p = file(actor)
        out["files"][actor] = digest(p)
        with p.open() as f:
            next(f)
            for line, (s, h) in zip(
                f, ((s, h) for s in TEST for h in HEROES), strict=True
            ):
                r = json.loads(line)
                if s != r["opening"] or h != r.get("hero", h):
                    raise ValueError("wrong replay order")
                if r["won"]:
                    out["wins"].append(explain(actor, h, r))
    Path("results/graph66-wins.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
