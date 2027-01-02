"""Reconcile held-out starts, paired metrics, choice distributions and event receipts."""

import json
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import g129_report as report
import g130_play as play
from g26_eval import HEROES, encode
from g65_panel import paired
from v8_collect import digest

PRIMARY = "dense"
KEYS = ("parent", *play.NEW)
AUX = ("audit", "training", "events", "diagnostics", "opportunity", "follow", "boss")


def file(tag=""):
    return Path(f"results/graph130{tag}.json")


def read(tag):
    return json.loads(file(tag).read_text())


def save(tag, value):
    p = file(tag)
    p.write_text(encode(value) + "\n")
    return digest(p)


def normal(keys, groups, expected):
    out = {}
    for h in HEROES:
        rates = {}
        for k in keys:
            rows = [(s, d) for hero, s, d in groups[k] if hero == h]
            if [s for s, _ in rows] != expected:
                raise ValueError("mismatched events")
            rates[k] = [
                d.get("has_active" if h == "Ironclad" else "renewed_fights", 0)
                / max(1, d["battles"])
                for _, d in rows
            ]
        out[h] = {
            "actors": {k: paired(v) for k, v in rates.items()},
            "paired": {
                a + "-" + b: paired(
                    [i - j for i, j in zip(rates[a], rates[b], strict=True)]
                )
                for a, b in play.PAIRS
            },
        }
    return out


def main():
    locks = {k: play.stamp(k) for k in play.ARMS}
    parity = read("-audit")["parity"]
    if any(parity[k]["actor"] != v for k, v in locks.items()):
        raise ValueError("missing audit")
    games = {k: play.read(k) for k in play.ARMS}
    if any(
        [r["opening"] for r in v[h]] != play.TEST
        for v in games.values()
        for h in HEROES
    ):
        raise ValueError("changed starts")
    files = {k: digest(play.file(k)) for k in games}
    battles = read("-events")
    if any(battles["source"][k]["records"] != files[k] for k in games):
        raise ValueError("changed evidence")
    groups = {
        k: json.loads((play.BASE / f"{k}-battles.json").read_text())["samples"]
        for k in games
    }
    out = {
        "primary": PRIMARY,
        "locks": locks,
        "files": files,
        "tables": {tag: digest(file("-" + tag)) for tag in AUX},
        "code": {
            str(p): digest(p)
            for p in sorted(Path(".").glob("g130_*.py"))
            if p.name not in ("g130_release.py", "g130_write.py")
        },
        "analysis": {
            p: digest(Path(p))
            for p in (
                "g129_report.py",
                "g109_report.py",
                "g91_report.py",
                "g111_graph.py",
                "g124_report.py",
                "g118_report.py",
                "g92_match.py",
                "g86_picks.py",
                "g104_context.py",
                "g100_wins.py",
                "g101_validation.py",
                "g104_report.py",
                "g98_report.py",
                "g75_report.py",
                "g66_picks.py",
                "g65_panel.py",
                "g116_winlog.py",
            )
        },
        "per_start": normal(games, groups, play.TEST),
        "threshold": {
            h: {k: report.reach(rs[h]) for k, rs in games.items()} for h in HEROES
        },
        "act2_path": {
            h: {k: report.second_act(rs[h]) for k, rs in games.items()} for h in HEROES
        },
    }
    out["audit"] = out["tables"]["audit"]
    with patch.multiple(report, ACTORS=KEYS, PRIMARY=PRIMARY, PAIRS=play.PAIRS):
        out["tables"]["choices_table"] = save("-choices", report.draft(games, files))
    with patch.multiple(
        report.graph, read=lambda _: games[PRIMARY], file=lambda _: play.file(PRIMARY)
    ):
        out["tables"]["graph"] = save("-graph", report.graph.report())
    out["tables"]["usage"] = save(
        "-usage",
        {
            k: {"records": files[k], "heroes": {h: report.use(v[h]) for h in HEROES}}
            for k, v in games.items()
        },
    )
    out["verified_wins"] = [
        report.review(k, r, play.settings)
        for k, rs in games.items()
        for h in HEROES
        for r in rs[h]
        if r["won"]
    ]
    with patch.multiple(report.common, PAIRS=play.PAIRS, settings=play.settings):
        out["winning_output"] = [
            report.supplement(r, report.common.finish(r), play.settings)
            for r in out["verified_wins"]
        ]
        for h in HEROES:
            out[h] = report.common.summarize(games, h)
    save("", out)
    print(
        len(games) * len(HEROES) * len(play.TEST),
        "starts",
        len(out["verified_wins"]),
        "wins",
    )


if __name__ == "__main__":
    main()
