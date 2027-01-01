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
import g118_report as previous
from g26_eval import HEROES, encode
from g75_report import use
from g91_report import ROOT
from g100_wins import review
from g116_winlog import supplement
from g118_report import factorial, reversals, second_act
from g124_play import ARMS, PAIRS, TEST, file, read, settings, stamp
from v8_collect import digest

PRIMARY = "joint"
ACTORS = ("parent", "joint")


def result(tag=""):
    return ROOT / f"graph124{tag}.json"


def save(tag, value):
    path = result(tag)
    path.write_text(encode(value) + "\n")
    return digest(path)


def draft(games, files):
    with patch.multiple(previous, ACTORS=ACTORS, PRIMARY=PRIMARY):
        return previous.draft(games, files)


def unassisted():
    """Replay the stored logits against an independent zero-offset network call."""
    import torch

    from g53_audit import infer
    from g76_train import read_net
    from g124_audit import sample
    from g124_play import folder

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


def reach(rows):
    """Check threshold support separately from the terminal win gate."""
    groups = {}
    for key, subset in (
        ("all", rows),
        ("cleared_act2", [r for r in rows if r["act2"]]),
        ("act3_boss", [r for r in rows if r["bosses3"]]),
    ):
        y = [r["complete_j"] for r in subset]
        groups[key] = {
            "runs": len(y),
            "above": sum(x >= 0.70 for x in y),
            "mean": float(np.mean(y)) if y else None,
            "max": max(y, default=None),
            "p95": float(np.quantile(y, 0.95)) if y else None,
        }
    return groups


def main():
    from g121_publish import portable

    for tag in ("-training",):
        data = json.loads(result(tag).read_text())
        cleaned = portable(data)
        if cleaned != data:
            save(tag, cleaned)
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
        "threshold": {h: {k: reach(v[h]) for k, v in games.items()} for h in HEROES},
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
                "joyrm/tail124.py",
                "joyrm/streak124.py",
                "g118_report.py",
                "g118_receipts.py",
                "g118_bank.py",
                "g118_train.py",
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
                "g121_publish.py",
            )
        },
        "code": {
            str(p): digest(p)
            for p in sorted(Path(".").glob("g124_*.py"))
            if p.name != "g124_release.py"
        },
        "tables": {
            tag: digest(result("-" + tag))
            for tag in (
                "training",
                "audit",
                "transfer",
                "tail",
                "search",
                "graphfit",
                "credit",
                "learning",
                "cases",
                "streak",
                "lineage",
                "opportunity",
                "entrytest",
            )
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
