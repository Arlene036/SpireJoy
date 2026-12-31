"""Full-run panel with one terminal rule, separate from restored and forced runs."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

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
from g91_report import COMMUNITY, ROOT
from g92_match import measure
from g98_report import prefix
from g100_wins import review
from g101_report import stages
from g104_context import GRAPH, measures
from g116_winlog import supplement
from g117_cross import effects
from g118_play import ARMS, NEW, PAIRS, SWAPS, TEST, file, read, settings, stamp
from v8_collect import digest

PRIMARY = "joint"
ACTORS = ("parent", "imitate", *NEW)


def result(tag=""):
    return ROOT / f"graph118{tag}.json"


def save(tag, value):
    path = result(tag)
    path.write_text(encode(value) + "\n")
    return digest(path)


def draft(games, files):
    names = json.loads(COMMUNITY.read_text())["community"]
    lex = load_vocab()
    words = {
        i: name(t).removesuffix("_CARD")
        for i, (kind, t) in vocab().items()
        if kind == "card"
    }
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
            "prefix": {
                t: prefix(games[PRIMARY][h], games[t][h]) for t in ("off", "boost")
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


def factorial(games):
    keys = ("parent", *SWAPS, PRIMARY)
    out = {}
    for h in HEROES:
        out[h] = {}
        for metric in (
            "act1",
            "act2",
            "won",
            "complete_j",
            "elite_clear",
            "boss_reach",
            "size",
            "skip_fraction",
        ):
            values = {
                k: np.array([r[metric] for r in games[k][h]], float) for k in keys
            }
            if any(not np.isfinite(x).all() for x in values.values()):
                raise ValueError("missing endpoint")
            out[h][metric] = {
                "means": {k: float(v.mean()) for k, v in values.items()},
                "effects": {k: paired(v) for k, v in effects(*values.values()).items()},
            }
    return out


def unassisted():
    """Replay the stored logits against an independent zero-offset network call."""
    import torch

    from g53_audit import infer
    from g76_train import read_net
    from g118_audit import sample
    from g118_play import folder

    seed = 254000000
    torch.set_num_threads(1)
    out = {}
    with torch.no_grad():
        for k in ACTORS:
            net = read_net(folder(ARMS[k]))
            rows = [
                r
                for h in HEROES
                for tag, r in sample(k, h, seed, settings)
                if tag == "combat"
            ]
            raw = infer(net, rows, "off")
            errors = []
            for t in (1.0, 0.30):
                errors.append(
                    max(
                        float(
                            np.max(np.abs(r["logits"] - r["edge"][:, 0] / t - z / 0.30))
                        )
                        for r, z in zip(rows, raw, strict=True)
                    )
                )
            if not errors[1] < 5e-4:
                raise ValueError("combat scores no longer match temperature")
            out[k] = {
                "decisions": len(rows),
                "subtract_unscaled": errors[0],
                "subtract_scaled": errors[1],
            }
    return out


def second_act(rows):
    entered = [r for r in rows if r["act1"]]
    stops = {k: 0 for k in ("monster", "elite", "boss", "unknown")}
    for r in entered:
        if not r["act2"]:
            reason = r["exit59"]["stop"]
            stops[reason if reason in stops else "unknown"] += 1
    return {
        "act1": len(entered),
        "cleared_one": sum(r["exit59"]["cleared"] >= 1 for r in entered),
        "cleared_three": sum(r["exit59"]["cleared"] >= 3 for r in entered),
        "boss_seen": sum(r["exit59"]["boss"] for r in entered),
        "defeats": stops,
        "act2": sum(int(r["act2"]) for r in entered),
    }


def reversals(left, right):
    if [x["opening"] for x in left] != [x["opening"] for x in right]:
        raise ValueError("unmatched runs")
    changes = {}
    for field in ("act1", "act2", "won"):
        signs = [
            int(x[field]) - int(y[field]) for x, y in zip(left, right, strict=True)
        ]
        changes[field] = {"gain": signs.count(1), "loss": signs.count(-1)}
    return changes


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
    out = {
        "files": files,
        "act2_path": {h: {k: second_act(games[k][h]) for k in ARMS} for h in HEROES},
        "reversals": {
            h: {a + "-" + b: reversals(games[a][h], games[b][h]) for a, b in PAIRS}
            for h in HEROES
        },
        "unassisted": unassisted(),
        "locks": locks,
        "primary": PRIMARY,
        "analyses": {
            f: digest(Path(f))
            for f in (
                "g53_audit.py",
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
                "g117_cross.py",
            )
        },
        "code": {
            str(p): digest(p)
            for p in sorted(Path(".").glob("g118_*.py"))
            if p.name != "g118_release.py"
        },
        "tables": {
            tag: digest(result("-" + tag))
            for tag in ("training", "effects", "audit", "witness", "split", "curve")
        },
    }
    with patch.multiple(
        graph, read=lambda _: games[PRIMARY], file=lambda _: file(PRIMARY)
    ):
        out["tables"]["graph"] = save("-graph", graph.report())
    out["tables"]["cross"] = save("-cross", factorial(games))
    out["tables"]["picks"] = save("-choices", draft(games, files))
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
