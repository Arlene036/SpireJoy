"""Produce matched outcome and action tables using the unchanged evaluation protocol."""

import math
import zlib
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import json

import g140_play as play
from g26_eval import HEROES, encode
from g65_panel import paired
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

PRIMARY = "joint"
AUX = (
    "audit",
    "training",
    "events",
    "diagnostics",
    "opportunity",
    "engine",
    "wins",
    "natural",
    "resume",
    "diagnostics-panel",
    "strength",
    "startup",
    "delay",
    "case",
)


def file(tag=""):
    return Path(f"results/graph140{tag}.json")


def read(tag):
    return json.loads(file(tag).read_text())


def outcomes():
    """Keep opening-level transitions for themes and failure locations."""
    actors = {}
    for k in play.ARMS:
        rows = json.loads((play.BASE / f"{k}-battles.json").read_text())["samples"]
        actors[k] = {}
        for h in HEROES:
            by_start = [(s, r) for hero, s, r in rows if h == hero]
            if [s for s, _ in by_start] != play.TEST:
                raise ValueError("unpaired actor")
            actors[k][h] = [r for _, r in by_start]
    return actors


def transitions(now, ref, field):
    delta = [a.get(field, 0) - b.get(field, 0) for a, b in zip(now, ref, strict=True)]
    if not set(delta).issubset({-1, 0, 1}):
        raise ValueError("expected binary comparison")
    return {"more": delta.count(1), "fewer": delta.count(-1), "change": paired(delta)}


def contrasts(local, bridge, context, joint):
    """Paired factorial contrasts, in that order, before pooling over starts."""
    return (
        0.5 * ((bridge - local) + (joint - context)),
        0.5 * ((context - local) + (joint - bridge)),
        (joint - bridge) - (context - local),
    )


def factorial(actors):
    fields = ("won", "act1", "act2", "complete_j", "all_theme_two_wins")
    rows = {k: play.read(k) for k in play.NEW}
    result = {}
    for hero in HEROES:
        effects = {key: {} for key in ("prompt_search", "future_credit", "interaction")}
        for field in fields:
            values = []
            for i, s in enumerate(play.TEST):
                points = []
                for k in ("local", "bridge", "context", "joint"):
                    x = rows[k][hero][i]
                    if x["opening"] != s:
                        raise ValueError("different test openings")
                    if field == "all_theme_two_wins":
                        points.append(actors[k][hero][i].get(field, 0))
                    else:
                        points.append(x[field])
                values.append(contrasts(*points))
            for key, delta in zip(effects, zip(*values, strict=True), strict=True):
                effects[key][field] = paired(delta)
        result[hero] = effects
    return result


def needed(scores):
    """Minimum number of later perfect scores, without assuming any particular route."""
    if not scores or any(not 0 <= s <= 1.0000001 for s in scores):
        raise ValueError("invalid prefix")
    return max(0, math.ceil((0.70 * len(scores) - sum(scores)) / 0.30 - 1e-9))


def ceiling():
    groups = {}
    for h, rows in play.read(PRIMARY).items():
        records = []
        for r in rows:
            if not r["act2"]:
                continue
            p = play.path(PRIMARY, h, r["opening"])
            if digest(p) != r["event_hash"]:
                raise ValueError("bad trajectory")
            battles = json.loads(zlib.decompress(p.read_bytes()))["bosses"].values()
            prefix = [
                scalar(credit(x, limit=window(x, True))[0])
                for x in battles
                if x["act"] < 3
            ]
            n = len(battles) - len(prefix)
            if n:
                records.append(
                    {
                        "prefix": len(prefix),
                        "prior_sum": sum(prefix),
                        "observed": n,
                        "required": needed(prefix),
                        "best_observed_length": (sum(prefix) + n) / (len(prefix) + n),
                    }
                )
        groups[h] = records
    return groups


def save(tag, doc):
    if not tag:
        doc["code"].update(
            {
                p.name: digest(p)
                for p in sorted(Path().glob("g140_*.py"))
                if p.name not in ("g140_release.py", "g140_write.py")
            }
        )
        if doc["primary"] != PRIMARY or set(doc["files"]) != set(play.ARMS):
            raise ValueError("wrong evaluation policy")
        doc["analysis"]["g130_report.py"] = digest(Path("g130_report.py"))
        doc["joint_metrics"] = {}
        actors = outcomes()
        doc["ceiling"] = ceiling()
        doc["factorial"] = factorial(actors)
        doc["transitions"] = {
            h: {
                a + "-" + b: {
                    field: transitions(actors[a][h], actors[b][h], field)
                    for field in (
                        "all_theme_two_wins",
                        "second_theme_two_wins",
                        "failed_act1_elite",
                        "failed_act1_boss",
                        "failed_act1_monster",
                        "metrics_any_high",
                        "pair_high",
                        "second_pair_high",
                    )
                }
                for a, b in play.PAIRS
            }
            for h in HEROES
        }
        for key, heroes in actors.items():
            for h, data in heroes.items():
                doc["joint_metrics"].setdefault(h, {})[key] = {
                    k: sum(r.get(k, 0) for r in data)
                    for k in (
                        "second_theme_entered",
                        "second_theme_two_fights",
                        "second_theme_twice",
                        "second_theme_two_wins",
                        "second_energy_twice",
                        "second_energy_two_wins",
                        "all_theme_twice",
                        "all_theme_two_wins",
                        "all_energy_twice",
                        "all_energy_two_wins",
                        "pair_high",
                        "second_pair_high",
                        "last_high",
                        "last_two_high",
                    )
                }
    p = file(tag)
    p.write_text(encode(doc) + "\n")
    return digest(p)


def main():
    import g130_report as prev

    with patch.multiple(
        prev,
        play=play,
        PRIMARY=PRIMARY,
        KEYS=play.NORMAL,
        AUX=AUX,
        read=read,
        save=save,
        file=file,
    ):
        prev.main()


if __name__ == "__main__":
    main()
