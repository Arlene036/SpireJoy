"""Read-only, all-card audit of frozen validation runs. Never used by the trainer.

Reward choices, end decks and Act III boss events are different observations.
No inference about the origin of a card from its name alone.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from effect_rules import load_vocab
from v9_collect import ACTOR, PANEL, PARENT, ROLES, digest, read, weights


def observe(game, vocab):
    if any(k in game for k in ("fork", "explore", "suffix_law")) or game["start"]:
        raise ValueError("expected one unbranched validation game")
    result = defaultdict(Counter)
    for _, _, options, choice, _ in game["picks"]:
        offers = {
            i: vocab[token][1].removesuffix("_CARD")
            for i, (kind, token) in enumerate(options)
            if kind == 17
        }
        for card in set(offers.values()):
            result[card]["offers"] += 1
        if choice in offers:
            result[offers[choice]]["taken"] += 1
    for card, _ in game["deck"]:
        result[card.removesuffix("_CARD")]["end_copies"] += 1
    for boss in game["bosses"].values():
        generated = set()
        turns = defaultdict(set)
        for idx, (serial, (turn, _, _, event)) in enumerate(boss["events"]):
            if serial != idx:
                raise ValueError("invalid event order")
            tag = event[0]
            if tag not in ("gen", "play", "draw"):
                continue
            uid, card = event[1], event[2].removesuffix("_CARD")
            if uid <= 0:
                raise ValueError("missing instance")
            if tag == "gen":
                generated.add(uid)
                result[card]["generated"] += 1
            elif tag == "draw":
                result[card]["draws"] += 1
            elif event[3]:
                result[card]["auto"] += 1
            elif uid in generated:
                result[card]["manual_generated"] += 1
            else:
                result[card]["manual_no_gen_seen"] += 1
                turns[card, uid].add(turn)
        for (card, _), seen in turns.items():
            if len(seen) > 1:
                result[card]["repeat_instances"] += 1
    for row in result.values():
        for key in tuple(row):
            row[key + "_runs"] = 1
        if row["taken"]:
            row["taken_wins"] = int(game["won"])
            row["taken_boss_runs"] = int(bool(game["bosses"]))
            row["taken_and_manual_runs"] = int(bool(row["manual_no_gen_seen"]))
    return result


def summarize(paths, vocab):
    totals = {role: defaultdict(Counter) for role in ROLES}
    seen = set()
    for role, seed, file in paths:
        if (role, seed) in seen:
            raise ValueError("duplicate start")
        seen.add((role, seed))
        (game,) = read(file)
        for card, row in observe(game, vocab).items():
            totals[role][card].update(row)
    return totals


def run(folder, name, control, anchor):
    from v95_repeat import DEST, NEW
    from v98_run import REFERENCE

    if len({name, anchor, "V8-B"}) != 3 or set(NEW).intersection(PANEL):
        raise ValueError("invalid policies or duplicate starts")
    for p in (folder, control):
        if not (p / "complete").is_file():
            raise ValueError("run not frozen")
    specs = {
        "V8-B": (PARENT, REFERENCE / "reference/V8-B", DEST / "V8-B"),
        anchor: (control / "V9", control / "eval", control / "repeat" / anchor),
        name: (folder / "V9", folder / "eval", folder / "repeat" / name),
    }
    vocab = load_vocab()
    with (folder / "pooled.csv").open() as f:
        expected = {(x["role"], x["card"]): x for x in csv.DictReader(f)}
    output = []
    keys = (
        "offers",
        "taken",
        "end_copies",
        "draws",
        "generated",
        "manual_generated",
        "manual_no_gen_seen",
        "auto",
        "repeat_instances",
    )
    fields = [x for k in keys for x in (k, k + "_runs")] + [
        "taken_wins",
        "taken_boss_runs",
        "taken_and_manual_runs",
    ]
    for label, (model, first, second) in specs.items():
        paths = []
        for root, seeds in ((first, PANEL), (second, NEW)):
            cfg = json.loads((root / "config.json").read_text())
            if cfg != [
                "eval",
                digest(ACTOR),
                *map(digest, weights(model)),
                list(seeds),
            ]:
                raise ValueError("wrong simulator, checkpoint or panel")
            paths.extend((r, s, root / f"{r}-{s}.gz") for r in ROLES for s in seeds)
        data = summarize(paths, vocab)
        for (role, card), row in expected.items():
            stats = data[role].get(card, Counter())
            if (stats["offers"], stats["taken"]) != (
                int(row[label + "_offered"]),
                int(row[label + "_taken"]),
            ):
                raise ValueError("reward counts do not match evaluation")
        for role, cards in data.items():
            for card, stats in sorted(cards.items()):
                if stats["offers"] and (role, card) not in expected:
                    raise ValueError("unreported card offer")
                output.append(
                    [
                        label,
                        role,
                        card,
                        len(NEW) + len(PANEL),
                        *(stats[k] for k in fields),
                    ]
                )
    with (folder / "usage.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["policy", "role", "card", "starts", *fields])
        writer.writerows(output)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("name")
    cli.add_argument("control", type=Path)
    cli.add_argument("anchor")
    run(**vars(cli.parse_args()))
