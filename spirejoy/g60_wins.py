"""Independently replay each win and expose the frozen Pulse decision beside JoyRM."""

import json
from collections import Counter
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g60_boost import CONFIG
from g60_eval import file
from g60_play import ARMS, settings
from g60_policy import BASE, TEST
from joyrm.settled30 import evaluate
from pulse_reward import REFERENCE, Pulse, measure, norm_styles, raw_styles
from v8_collect import digest


def explain(actor, h, row):
    cmd, env = settings("full" if actor == "boost" else actor, h, row["opening"], False)
    if actor == "boost":
        env["SPIRE_RELATION"] = str(CONFIG)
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
    for actor in (*ARMS, "boost"):
        p = file(actor) if actor != "boost" else BASE / "boost-results.jsonl"
        out["files"][actor] = digest(p)
        with p.open() as f:
            if actor != "boost":
                next(f)
            for line, (s, h) in zip(
                f, ((s, h) for s in TEST for h in HEROES), strict=True
            ):
                r = json.loads(line)
                if s != r["opening"] or h != r.get("hero", h):
                    raise ValueError("wrong replay order")
                if r["won"]:
                    out["wins"].append(explain(actor, h, r))
    Path("results/graph60-wins.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
