"""Natural starts, community reference, equal-menu diagnostics and replayed wins."""

import json
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import g109_report as common
import g111_graph as graph
from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g29_usage import name, vocab
from g65_panel import paired
from g66_picks import counts
from g75_report import use
from g86_picks import common_size
from g91_report import COMMUNITY, ROOT
from g92_match import measure
from g100_wins import review
from g101_report import stages
from g104_context import GRAPH, measures
from g116_winlog import supplement
from g118_report import reversals, second_act
from g124_report import reach
from g128_play import ARMS, NEW, PAIRS, TEST, file, read, settings, stamp
from v8_collect import digest

PRIMARY = "joint"
ACTORS = ("parent", *NEW)


def result(tag=""):
    return ROOT / f"graph128{tag}.json"


def save(tag, doc):
    p = result(tag)
    p.write_text(encode(doc) + "\n")
    return digest(p)


def draft(games, files):
    names = json.loads(COMMUNITY.read_text())["community"]
    lex = load_vocab()
    words = {i: name(t) for i, (kind, t) in vocab().items() if kind == "card"}
    nodes = {v["id"]: v for v in json.loads(GRAPH.read_text())["nodes"]}
    out = {
        "source": files[PRIMARY],
        "files": files,
        "knowledge": digest(GRAPH),
        "community": digest(COMMUNITY),
        "groups": {},
    }
    for h in HEROES:
        keys = list(names[h])
        out[h] = {
            "fields": keys + ["skip"],
            "counts": {
                k: counts(v[h], keys, lex).sum(0).astype(int).tolist()
                for k, v in games.items()
            },
            "by_act": {k: stages(v[h]) for k, v in games.items()},
            "menus": {k: measure(games[k][h], keys, lex) for k in ACTORS},
            "common_size": {
                a + "-" + b: common_size(games[a][h], games[b][h]) for a, b in PAIRS
            },
        }
        for t in keys:
            for i, group in enumerate(nodes.get(t, {}).get("groups", [])):
                targets = sorted(group["targets"])
                out["groups"][f"{t}/{i}"] = {
                    "need": group["need"],
                    "targets": targets,
                    "actors": {
                        k: measures(games[k][h], t, set(targets), words) for k in ACTORS
                    },
                }
    return out


def interactions(games, h):
    """Contrast the four policies on the same opening before resampling."""
    arms = ("parent", "build_only", "combat_only", "joint")

    def rate(row, name):
        if name == "joy_win":
            return float(row["won"] and row["complete_j"] >= 0.70)
        return float(row[name])

    rows = list(zip(*(games[k][h] for k in arms), strict=True))
    return {
        key: paired(
            [
                rate(a, key) - rate(b, key) - rate(c, key) + rate(d, key)
                for a, b, c, d in rows
            ]
        )
        for key in ("act1", "act2", "won", "complete_j", "joy_win")
    }


def main():
    locks = {k: stamp(k) for k in ARMS}
    parity = json.loads(result("-audit").read_text())["parity"]
    if any(parity[k]["actor"] != v for k, v in locks.items()):
        raise ValueError("changed actor")
    games = {k: read(k) for k in ARMS}
    if any(
        [r["opening"] for r in v[h]] != TEST for v in games.values() for h in HEROES
    ):
        raise ValueError("different openings")
    files = {k: digest(file(k)) for k in ARMS}
    receipts = json.loads(result("-events").read_text())
    if any(receipts["source"][k]["records"] != files[k] for k in ARMS):
        raise ValueError("different battle records")
    out = {
        "files": files,
        "locks": locks,
        "primary": PRIMARY,
        "interaction": {h: interactions(games, h) for h in HEROES},
        "threshold": {h: {k: reach(v[h]) for k, v in games.items()} for h in HEROES},
        "act2_path": {h: {k: second_act(games[k][h]) for k in ARMS} for h in HEROES},
        "reversals": {
            h: {a + "-" + b: reversals(games[a][h], games[b][h]) for a, b in PAIRS}
            for h in HEROES
        },
        "code": {
            str(p): digest(p)
            for p in sorted(Path(".").glob("g128_*.py"))
            if p.name != "g128_release.py"
        },
        "analyses": {
            f: digest(Path(f))
            for f in (
                "g65_panel.py",
                "g118_report.py",
                "g124_report.py",
                "g109_report.py",
                "g101_report.py",
                "g104_report.py",
                "g75_report.py",
                "g66_picks.py",
                "g86_picks.py",
                "g92_match.py",
                "g100_wins.py",
                "g104_context.py",
                "g116_winlog.py",
                "g111_graph.py",
                "g91_report.py",
                "g98_report.py",
                "g101_validation.py",
                "g120_fit.py",
                "g120_train.py",
            )
        },
        "tables": {
            tag: digest(result("-" + tag))
            for tag in (
                "training",
                "alignment",
                "startup",
                "scale",
                "audit",
                "cross",
                "events",
                "signal",
                "opportunity",
            )
        },
    }
    with patch.multiple(
        graph, read=lambda _: games[PRIMARY], file=lambda _: file(PRIMARY)
    ):
        out["tables"]["graph"] = save("-graph", graph.report())
    out["tables"]["choices_table"] = save("-choices", draft(games, files))
    out["tables"]["usage"] = save(
        "-usage",
        {
            k: {"records": files[k], "heroes": {h: use(rows[h]) for h in HEROES}}
            for k, rows in games.items()
        },
    )
    out["audit"] = out["tables"]["audit"]
    out["verified_wins"] = [
        review(k, r, settings)
        for k, rows in games.items()
        for h in HEROES
        for r in rows[h]
        if r["won"]
    ]
    with patch.multiple(common, PAIRS=PAIRS, settings=settings):
        out["winning_output"] = [
            supplement(r, common.finish(r), settings) for r in out["verified_wins"]
        ]
        for h in HEROES:
            out[h] = common.summarize(games, h)
    save("", out)
    print(
        len(games) * len(HEROES) * len(TEST),
        "starts",
        len(out["verified_wins"]),
        "wins",
    )


if __name__ == "__main__":
    main()
