"""One paired panel and one fixed JoyRM ruler, including diagnostic replays."""

import json
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    from g57_uid import install

    install()

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g29_usage import name, vocab
from g53_screen import execute
from g65_panel import paired
from g66_picks import counts
from g75_report import use
from g86_picks import common_size
from g91_report import COMMUNITY, ROOT, describe
from g92_match import measure
from g98_report import extra, prefix
from g100_wins import review
from g101_report import stages
from g101_validation import funnel
from g104_context import GRAPH, measures
from g104_report import TARGETS
from g106_eval import file, read
from g106_play import ARMS, CELLS, PAIRS, settings, stamp
from g106_proof import RESULT
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def save(tag, obj):
    path = ROOT / ("graph106" + tag + ".json")
    path.write_text(encode(obj) + "\n")
    return digest(path)


def table(games, files):
    names = json.loads(COMMUNITY.read_text())["community"]
    lex = load_vocab()
    words = {
        i: name(t).removesuffix("_CARD")
        for i, (kind, t) in vocab().items()
        if kind == "card"
    }
    nodes = {n["id"]: n for n in json.loads(GRAPH.read_text())["nodes"]}
    out = {
        "source": files["full"],
        "files": files,
        "community": digest(COMMUNITY),
        "knowledge": digest(GRAPH),
        "groups": {},
    }
    for h in HEROES:
        keys = list(names[h])
        out[h] = {
            "fields": keys + ["skip"],
            "by_act": {k: stages(rows[h]) for k, rows in games.items()},
            "counts": {
                k: counts(rows[h], keys, lex).sum(0).astype(int).tolist()
                for k, rows in games.items()
            },
            "fixed_full": measure(games["full"][h], keys, lex),
            "prefix": {
                a + "-" + b: prefix(games[a][h], games[b][h])
                for a, b in (("full", "off"), ("boost", "full"))
            },
            "common_size": {
                a + "-" + b: common_size(games[a][h], games[b][h]) for a, b in PAIRS
            },
        }
        for t in keys:
            for i, group in enumerate(nodes.get(t, {}).get("groups", [])):
                target = sorted(group["targets"])
                out["groups"][f"{t}/{i}"] = {
                    "need": group["need"],
                    "targets": target,
                    "actors": {
                        k: measures(games[k][h], t, set(target), words) for k in CELLS
                    },
                }
    return out


def summarize(games, h):
    rows = {k: v[h] for k, v in games.items()}
    x = {k: [extra(r) for r in rs] for k, rs in rows.items()}
    return {
        "cells": {k: describe(rs, x[k]) for k, rs in rows.items()},
        "progress": {k: funnel(rs) for k, rs in rows.items()},
        "comparisons": {
            a + "-" + b: {
                t: paired([u[t] - v[t] for u, v in zip(x[a], x[b], strict=True)])
                for t in TARGETS
            }
            for a, b in PAIRS
        },
    }


def attribution(b):
    events, plays = timeline(b)
    paid = Counter()
    for i, node, amount in raw(b, window(b, True), True)["ledger"]:
        if events[i][1][3][0] == "hit" and node in plays:
            paid[plays[node].key] += amount
    return {
        "encounter": b["boss"],
        "plays": Counter(p.key for p in plays.values()),
        "instances": Counter(k for k, _ in {(p.key, p.uid) for p in plays.values()}),
        "credited_hits": paid,
        "total": sum(paid.values()),
    }


def finish(record):
    c, e = settings(record["key"], record["hero"], record["opening"])
    g = json.loads(execute(c, e).stdout)
    battles = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    late = [attribution(b) for b in battles if b["act"] == 3 and b["room"] == "boss"]
    if (
        not g["won"]
        or g["retry"]
        or g["restart62"]
        or len(g["deck"]) != record["size"]
        or any(
            a["encounter"] != b["boss"] or sum(a["plays"].values()) != b["played"]
            for a, b in zip(late, record["final_bosses"], strict=True)
        )
    ):
        raise ValueError("victory changed")
    return {
        "key": record["key"],
        "hero": record["hero"],
        "opening": record["opening"],
        "terminal_counts": Counter(k for k, _ in g["deck"]),
        "start_sizes": [b["original"][1] for b in battles],
        "late_hits": late,
    }


def main():
    locks = {k: stamp(k) for k in ARMS}
    audit = ROOT / "graph106-audit.json"
    proof = json.loads(audit.read_text())
    if any(proof["parity"][k]["actor"] != v for k, v in locks.items()):
        raise ValueError("unchecked policy")
    games = {k: read(k) for k in ARMS}
    files = {k: digest(file(k)) for k in games}
    usage = {
        k: {"records": files[k], "heroes": {h: use(rows[h]) for h in HEROES}}
        for k, rows in games.items()
    }
    save("-usage", usage)
    out = {
        "locks": locks,
        "files": files,
        "audit": digest(audit),
        "training": digest(RESULT),
        "picks": save("-choices", table(games, files)),
        "code": {
            str(p): digest(p)
            for p in sorted(Path(".").glob("g106_*.py"))
            if p.name != "g106_release.py"
        },
        "analyses": {
            p: digest(Path(p))
            for p in (
                "g91_report.py",
                "g97_report.py",
                "g98_report.py",
                "g100_wins.py",
                "g104_context.py",
                "g104_report.py",
                "g103_report.py",
                "g101_validation.py",
                "g101_report.py",
                "g92_match.py",
                "g103_late.py",
                "g105_signal.py",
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
    out["winning_output"] = [finish(x) for x in out["verified_wins"]]
    for h in HEROES:
        out[h] = summarize(games, h)
    save("", out)
    print(
        sum(len(r) for z in games.values() for r in z.values()),
        "full starts",
        len(out["verified_wins"]),
        "wins",
    )


if __name__ == "__main__":
    main()
