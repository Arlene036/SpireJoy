"""One paired panel and one fixed JoyRM ruler, including diagnostic replays."""

import json
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import g109_report as common
import g111_graph as graph
from g26_eval import HEROES, encode
from g75_report import use
from g91_report import ROOT
from g100_wins import review
from g115_eval import ARMS, PAIRS, file, read, settings, stamp
from g115_proof import RESULT
from g115_winlog import supplement
from v8_collect import digest


def save(tag, obj):
    path = ROOT / ("graph115" + tag + ".json")
    path.write_text(encode(obj) + "\n")
    return digest(path)


def table(games, files):
    with patch.object(common, "PAIRS", PAIRS):
        return common.table(games, files)


def summarize(games, h):
    with patch.object(common, "PAIRS", PAIRS):
        return common.summarize(games, h)


def finish(record):
    with patch.object(common, "settings", settings):
        return supplement(record, common.finish(record), settings)


def main():
    locks = {k: stamp(k) for k in ARMS}
    audit = ROOT / "graph115-audit.json"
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
    with patch.multiple(graph, read=read, file=file):
        save("-graph", graph.report())

    out = {
        "locks": locks,
        "files": files,
        "audit": digest(audit),
        "training": digest(RESULT),
        "picks": save("-choices", table(games, files)),
        "code": {
            str(p): digest(p)
            for p in sorted(Path(".").glob("g115_*.py"))
            if p.name != "g115_release.py"
        },
        "analyses": {
            p: digest(Path(p))
            for p in (
                "g114_transfer.py",
                "g114_receipts.py",
                "g114_recheck.py",
                "g114_train.py",
                "g114_play.py",
                "g114_bank.py",
                "joyrm/late115.py",
                "g113_bank.py",
                "g113_repeat_pairs.py",
                "g113_scale.py",
                "g113_transfer.py",
                "g113_play.py",
                "g113_train.py",
                "g91_report.py",
                "g111_graph.py",
                "g111_proof.py",
                "g111_rescue.py",
                "g111_train.py",
                "g111_stages.py",
                "g110_train.py",
                "g110_proof.py",
                "g109_report.py",
                "g106_report.py",
                "g106_fidelity.py",
                "g106_errors.py",
                "g106_proof.py",
                "g106_train.py",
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
