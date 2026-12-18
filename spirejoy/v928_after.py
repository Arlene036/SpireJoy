"""What followed each resolved manual play on its turn in the two late bosses?"""

import csv
import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from v9_collect import ACTOR, PANEL, ROLES, digest, read, weights


def after(game):
    if game["start"] or {"fork", "explore", "suffix_law"}.intersection(game):
        raise ValueError("expected a natural run")
    totals = defaultdict(Counter)
    for boss in game["bosses"].values():
        pending = []
        resolved = []
        last_draw = {}
        for pos, (serial, (turn, _, _, event)) in enumerate(boss["events"]):
            if pos != serial:
                raise ValueError("event order mismatch")
            if event[0] == "draw":
                last_draw[turn] = pos
            elif event[0] == "play":
                _, uid, card, auto, *_ = event
                pending.append((turn, uid, card, auto))
                if not auto:
                    totals[card.removesuffix("_CARD")]["manual"] += 1
            elif event[0] == "finish":
                if not pending or pending[-1][:3] != (turn, event[1], event[2]):
                    raise ValueError("unmatched play completion")
                _, _, card, auto = pending.pop()
                if not auto:
                    resolved.append((turn, pos, card.removesuffix("_CARD")))
        for turn, pos, card in resolved:
            totals[card]["resolved"] += 1
            totals[card]["later_draw"] += int(last_draw.get(turn, -1) > pos)
    for row in totals.values():
        for key in ("manual", "resolved", "later_draw"):
            row[key + "_runs"] = int(row[key] > 0)
    return totals


def run(folder, label):
    from v95_repeat import NEW

    if not (folder / "blend.complete").is_file() or len(set(PANEL) | set(NEW)) != 96:
        raise ValueError("incomplete panels")
    expected = {}
    with (folder / "usage.csv").open() as f:
        for row in csv.DictReader(f):
            n = int(row["manual_generated"]) + int(row["manual_no_gen_seen"])
            if row["policy"] == label and n:
                expected[row["role"], row["card"]] = n
    table = defaultdict(Counter)
    for where, seeds in ((folder / "eval", PANEL), (folder / "repeat" / label, NEW)):
        cfg = json.loads((where / "config.json").read_text())
        if cfg != [
            "eval",
            digest(ACTOR),
            *map(digest, weights(folder / "V9")),
            list(seeds),
        ]:
            raise ValueError("actor or schedule changed")
        for role in ROLES:
            for seed in seeds:
                (game,) = read(where / f"{role}-{seed}.gz")
                for card, stats in after(game).items():
                    table[role, card].update(stats)
    if expected != {k: v["manual"] for k, v in table.items()}:
        raise ValueError("manual counts disagree")
    keys = [k + s for k in ("manual", "resolved", "later_draw") for s in ("", "_runs")]
    with (folder / "after.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["policy", "role", "card", "starts", *keys])
        for (role, card), entry in sorted(table.items()):
            out.writerow([label, role, card, 96, *(entry[k] for k in keys)])


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--trial",
        choices=("28", "29", "30", "31", "32", "33", "34", "35"),
        default="28",
    )
    version = parser.parse_args().trial
    run(Path("runs/v9" + version), "V9." + version)
