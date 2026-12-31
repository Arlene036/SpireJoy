"""Shared A10 full-run ruler, unassisted controls and counterfactual menu probabilities."""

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
from g66_picks import counts
from g75_report import use
from g91_report import COMMUNITY, ROOT
from g92_match import measure
from g98_report import prefix
from g100_wins import review
from g101_report import stages
from g104_context import GRAPH, measures
from g116_winlog import supplement
from g117_play import ARMS, NEW, PAIRS, TEST, file, read, settings, stamp
from v8_collect import digest


def result(tag=""):
    return ROOT / f"graph117{tag}.json"


def save(tag, data):
    result(tag).write_text(encode(data) + "\n")
    return digest(result(tag))


def choices(games, files):
    names = json.loads(COMMUNITY.read_text())["community"]
    lex = load_vocab()
    words = {
        i: name(t).removesuffix("_CARD")
        for i, (kind, t) in vocab().items()
        if kind == "card"
    }
    nodes = {n["id"]: n for n in json.loads(GRAPH.read_text())["nodes"]}
    out = {
        "source": files["rescue"],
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
            "menus": {k: measure(games[k][h], keys, lex) for k in ("parent", *NEW)},
            "prefix": {
                a + "-" + b: prefix(games[a][h], games[b][h])
                for a, b in (
                    ("rescue", "off"),
                    ("boost", "rescue"),
                )
            },
        }
        for t in keys:
            for i, group in enumerate(nodes.get(t, {}).get("groups", [])):
                targets = sorted(group["targets"])
                out["groups"][f"{t}/{i}"] = {
                    "need": group["need"],
                    "targets": targets,
                    "actors": {
                        k: measures(games[k][h], t, set(targets), words)
                        for k in ("parent", *NEW)
                    },
                }
    return out


def finish(record):
    with patch.object(common, "settings", settings):
        return supplement(record, common.finish(record), settings)


def main():
    locks = {k: stamp(k) for k in ARMS}
    parity = json.loads(result("-audit").read_text())["parity"]
    if any(parity[k]["actor"] != v for k, v in locks.items()):
        raise ValueError("different policy")
    games = {k: read(k) for k in ARMS}
    if any(
        [r["opening"] for r in v[h]] != TEST for v in games.values() for h in HEROES
    ):
        raise ValueError("unaligned starts")
    files = {k: digest(file(k)) for k in ARMS}
    usage = {
        k: {"records": files[k], "heroes": {h: use(rows[h]) for h in HEROES}}
        for k, rows in games.items()
    }
    with patch.multiple(
        graph, read=lambda _: games["rescue"], file=lambda _: file("rescue")
    ):
        save("-graph", graph.report())
    out = {
        "files": files,
        "locks": locks,
        "picks": save("-choices", choices(games, files)),
        "usage": save("-usage", usage),
        "audit": digest(result("-audit")),
        "training": digest(result("-training")),
        "code": {
            str(p): digest(p)
            for p in sorted(Path(".").glob("g117_*.py"))
            if p.name != "g117_release.py"
        },
        "analyses": {
            f: digest(Path(f))
            for f in (
                "g109_report.py",
                "g111_graph.py",
                "g91_report.py",
                "g101_validation.py",
                "g98_report.py",
                "g100_wins.py",
                "g104_context.py",
                "g116_winlog.py",
                "g92_match.py",
                "g75_report.py",
                "g66_picks.py",
                "g101_report.py",
                "g104_report.py",
                "g106_report.py",
            )
        },
        "verified_wins": [
            review(k, r, settings)
            for k, rows in games.items()
            for h in HEROES
            for r in rows[h]
            if r["won"]
        ],
    }
    out["winning_output"] = [finish(r) for r in out["verified_wins"]]
    with patch.object(common, "PAIRS", PAIRS):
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
