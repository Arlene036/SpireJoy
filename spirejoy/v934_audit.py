"""Post-freeze counts for repeated use, paired by start, boss and duration."""

import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from v9_collect import ACTOR, PANEL, ROLES, digest, read, weights
from v9_score import raw
from v931_chain import connected_ids
from v932_focus import save_once
from v934_reuse import returns


def encounter(boss, cards):
    trace = raw(boss, k=None, detail=True)
    events = boss["events"]
    chain = connected_ids(boss, trace)
    repeat = returns(boss, trace)
    turns = {events[i][1][0] for i in repeat}
    length = max(1, trace["turns"])
    for node in trace["nodes"]:
        turn, _, _, action = events[node][1]
        k = action[2].removesuffix("_CARD")
        c = cards[k]
        c.update(plays=1, manual=int(not action[3]))
        if node in repeat:
            c.update(
                return_plays=1,
                manual_return=int(not action[3]),
                outside_chain_turn=int(turn not in chain),
            )
    return Counter(
        encounters=1,
        turns=length,
        connected_turns=len(chain),
        return_plays=len(repeat),
        return_turns=len(turns),
        return_only_turns=len(turns - chain),
        active_turns=len(chain | turns),
        with_return=int(bool(turns)),
        raised=int(4 * len(chain) < length and bool(turns - chain)),
    )


def run(trial):
    from v95_repeat import NEW

    labels = ["V9." + str(trial - 1), "V9." + str(trial)]
    paths = [Path("runs/v9" + str(i)) for i in (trial - 1, trial)]
    out = paths[1]
    ref = json.loads((out / "chain.json").read_text())["evaluation"]
    if not (out / "blend.complete").is_file() or len(set(PANEL) | set(NEW)) != 96:
        raise ValueError("unpaired starts or incomplete model")
    result = {}
    for role in ROLES:
        cards = {name: defaultdict(Counter) for name in labels}
        stats = {
            key: {name: Counter() for name in labels}
            for key in ("wins", "shared", "same_boss_turns")
        }
        for ids, sub in ((PANEL, "eval"), (NEW, "repeat")):
            folders = []
            for path, label in zip(paths, labels, strict=True):
                folder = path / sub if sub == "eval" else path / sub / label
                if json.loads((folder / "config.json").read_text()) != [
                    "eval",
                    digest(ACTOR),
                    *map(digest, weights(path / "V9")),
                    list(ids),
                ]:
                    raise ValueError("unpaired actor or split")
                folders.append(folder)
            for seed in ids:
                pair = []
                for folder, label in zip(folders, labels, strict=True):
                    (game,) = read(folder / f"{role}-{seed}.gz")
                    if game["start"] or {"fork", "explore", "suffix_law"}.intersection(
                        game
                    ):
                        raise ValueError("expected natural evaluation only")
                    fights = []
                    if game["won"]:
                        if len(game["bosses"]) != 2:
                            raise ValueError("incomplete endgame")
                        for _, boss in sorted(
                            game["bosses"].items(), key=lambda x: int(x[0])
                        ):
                            detail = encounter(boss, cards[label])
                            fights.append((boss["boss"], detail))
                            stats["wins"][label].update(detail)
                    pair.append(fights)
                if not all(pair):
                    continue
                for (a, x), (b, y) in zip(*pair, strict=True):
                    for label, item in zip(labels, (x, y), strict=True):
                        stats["shared"][label].update(item)
                        if a == b and x["turns"] == y["turns"]:
                            stats["same_boss_turns"][label].update(item)
        for label in labels:
            full = stats["wins"][label]
            base = ref[role]["policies"][label]
            if any(
                full[k] != base[k] for k in ("turns", "encounters", "connected_turns")
            ) or full["return_plays"] != sum(
                c["return_plays"] for c in cards[label].values()
            ):
                raise ValueError("inconsistent chain or card totals")
            if trial >= 34:
                reuse = json.loads((out / "reuse.json").read_text())["evaluation"][
                    role
                ]["policies"][label]
                if any(v != reuse[k] for k, v in full.items()):
                    raise ValueError("different return counts")
        result[role] = {**stats, "card_totals": cards}
    save_once(out / "redraw-audit.json", result)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--trial", type=int, choices=(33, 34, 35), required=True)
    run(parser.parse_args().trial)
