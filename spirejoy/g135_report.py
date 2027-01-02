"""Produce matched outcome and action tables using the unchanged evaluation protocol."""

from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import json

import g130_report as prev
import g135_play as play
from g26_eval import encode
from g65_panel import paired
from v8_collect import digest

PRIMARY = "first"
AUX = (
    "audit",
    "training",
    "events",
    "diagnostics",
    "opportunity",
    "engine",
    "startup",
    "wins",
    "transfer",
    "late",
    "finish",
    "confirm",
    "actions",
)


def file(tag=""):
    return Path(f"results/graph135{tag}.json")


def read(tag):
    return json.loads(file(tag).read_text())


def outcomes():
    """Keep opening-level transitions for themes and failure locations."""
    actors = {}
    for k in play.ARMS:
        rows = json.loads((play.BASE / f"{k}-battles.json").read_text())["samples"]
        actors[k] = {}
        for h in prev.HEROES:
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


def save(tag, doc):
    if not tag:
        doc["code"].update(
            {
                p.name: digest(p)
                for p in sorted(Path().glob("g135_*.py"))
                if p.name not in ("g135_release.py", "g135_write.py")
            }
        )
        if doc["primary"] != PRIMARY or set(doc["files"]) != set(play.ARMS):
            raise ValueError("wrong evaluation policy")
        doc["analysis"]["g130_report.py"] = digest(Path("g130_report.py"))
        doc["joint_metrics"] = {}
        actors = outcomes()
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
            for h in prev.HEROES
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
    from g135_late import ACTORS, STREAMS
    from g135_transfer import report

    probe = read("-late")
    if (
        probe["training"] != digest(file("-training"))
        or probe["actors"] != {k: play.stamp(k) for k in ACTORS}
        or probe["streams"] != list(STREAMS)
    ):
        raise ValueError("late restart inputs changed")
    prefixes = {}
    for k in ACTORS:
        rows = [r for r in probe["branches"] if r["actor"] == k]
        prefixes[k] = [
            (r["hero"], r["opening"], r["option"], r["prefix"]) for r in rows
        ]
        if any(
            r["opening"] in play.TEST or r["counts"]["trials"] != len(STREAMS)
            for r in rows
        ):
            raise ValueError("incomplete or held-out restart")
    expected = sum(c["first_act3"] for c in read("-training")["counts"].values())
    if any(
        len(set(pk)) != expected or pk != prefixes["guard"] for pk in prefixes.values()
    ):
        raise ValueError("different late prefixes")
    finish, confirm = read("-finish"), read("-confirm")
    if (
        finish["late"] != digest(file("-late"))
        or read("-actions")["confirm"] != digest(file("-confirm"))
        or confirm["finish"] != digest(file("-finish"))
        or finish["totals"]["endings"]
        != sum(b["counts"]["boss_won"] for b in probe["branches"])
        or set(confirm["streams"]) & set(STREAMS)
    ):
        raise ValueError("different boss samples")
    save("-transfer", report())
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
