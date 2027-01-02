"""Produce matched outcome and action tables using the unchanged evaluation protocol."""

import math
import zlib
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import json

import g143_play as play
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
    "support",
    "visibility",
    "switch",
    "sequence",
    "startup",
    "case",
)


def file(tag=""):
    return Path(f"results/graph143{tag}.json")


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
                for p in sorted(Path().glob("g143_*.py"))
                if p.name not in ("g143_release.py", "g143_write.py")
            }
        )
        if doc["primary"] != PRIMARY or set(doc["files"]) != set(play.ARMS):
            raise ValueError("wrong evaluation policy")
        doc["analysis"]["g130_report.py"] = digest(Path("g130_report.py"))
        doc["joint_metrics"] = {}
        actors = outcomes()
        doc["ceiling"] = ceiling()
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
    from g116_winlog import render
    from g143_natural import scaled

    original = prev.report.draft
    graph_report = prev.report.graph.report

    def draft(games, files):
        effective = {
            k: {h: scaled(k, rows) for h, rows in heroes.items()}
            for k, heroes in games.items()
        }
        return original(effective, files)

    def decompose():
        reader = prev.report.graph.read

        def effective(k):
            return {h: scaled(PRIMARY, rs) for h, rs in reader(k).items()}

        with patch.object(prev.report.graph, "read", effective):
            return graph_report()

    with (
        patch.object(prev.report, "draft", draft),
        patch.object(prev.report.graph, "report", decompose),
        patch.multiple(
            prev,
            play=play,
            PRIMARY=PRIMARY,
            KEYS=play.NORMAL,
            AUX=AUX,
            read=read,
            save=save,
            file=file,
        ),
    ):
        prev.main()

    nodes = json.loads(Path("knowledge/graph.json").read_text())["nodes"]
    text = render(read(""), read("-wins"), nodes).replace("Scratch 116", "Scratch 143")
    Path("GRAPH143_WINS.md").write_text(text)


if __name__ == "__main__":
    main()
