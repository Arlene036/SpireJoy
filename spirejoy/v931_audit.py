"""Post-freeze coverage of credited turns, distinct plays and matched durations."""

import csv
import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from v9_collect import ACTOR, PANEL, ROLES, digest, read, weights
from v931_chain import connected_turns, raw


def participation(boss):
    """Check the scalar count with a reverse walk and retain all contributing plays."""
    trace = raw(boss, k=None, detail=True)
    events = boss["events"]
    nodes = trace["nodes"]
    steps = defaultdict(set)
    for outcome, end, amount in trace["ledger"]:
        turn = events[outcome][1][0]
        if turn < 1 or amount <= 0:
            continue
        for b in trace["parents"][end]:
            for a in trace["parents"][b]:
                path = (a, b, end)
                if (
                    all(events[i][1][0] == turn for i in path)
                    and len({nodes[i] for i in path}) == 3
                ):
                    for slot, i in zip(("first", "middle", "last"), path, strict=True):
                        steps[i].add(slot)
    active = {events[i][1][0] for i in steps}
    if len(active) != connected_turns(boss, trace):
        raise ValueError("credit disagrees with training score")
    cards = defaultdict(Counter)
    for i in nodes:
        _, _, name, automatic, *_ = events[i][1][3]
        c = cards[name.removesuffix("_CARD")]
        c.update(
            plays=1,
            manual=int(not automatic),
            participating=int(i in steps),
            manual_participating=int(not automatic and i in steps),
        )
        c.update(steps.get(i, ()))
    return max(1, trace["turns"]), len(active), cards


def audit(control, trial):
    from v95_repeat import NEW

    version = (control, trial)
    root = Path("runs/v9" + trial)
    if not (root / "blend.complete").is_file() or len(set(PANEL) | set(NEW)) != 96:
        raise ValueError("incomplete freeze")
    ref = json.loads((root / "chain.json").read_text())["evaluation"]
    durations = {}
    table = defaultdict(Counter)
    for role in ROLES:
        d = defaultdict(Counter)
        same = Counter()
        for ids, group in ((PANEL, "eval"), (NEW, "repeat")):
            dirs = []
            for v in version:
                p = Path("runs/v9" + v)
                folder = p / group if group == "eval" else p / group / ("V9." + v)
                if json.loads((folder / "config.json").read_text()) != [
                    "eval",
                    digest(ACTOR),
                    *map(digest, weights(p / "V9")),
                    list(ids),
                ]:
                    raise ValueError("changed actors or schedule")
                dirs.append(folder)
            for seed in ids:
                pair = []
                for v, folder in zip(version, dirs, strict=True):
                    (game,) = read(folder / f"{role}-{seed}.gz")
                    if game["start"] or {"fork", "explore", "suffix_law"}.intersection(
                        game
                    ):
                        raise ValueError("expected natural games")
                    rows = []
                    game_counts = defaultdict(Counter)
                    if game["won"]:
                        for _, boss in sorted(
                            game["bosses"].items(), key=lambda it: int(it[0])
                        ):
                            t, n, cards = participation(boss)
                            rows.append((boss["boss"], t, n))
                            for card, counts in cards.items():
                                game_counts[card].update(counts)
                            for j in (
                                "all",
                                "1-4" if t <= 4 else "5-8" if t <= 8 else "9+",
                            ):
                                d[v, j].update(
                                    n=1,
                                    turns=t,
                                    active=n,
                                    repeat=int(n > 1),
                                    capped=int(4 * n >= t),
                                    one_at_cap=int(4 * n >= t and n == 1),
                                )
                        for card, counts in game_counts.items():
                            line = table["V9." + v, role, card]
                            line.update(counts)
                            line.update(
                                wins_with_play=1,
                                wins_participating=int(counts["participating"] > 0),
                            )
                    pair.append(rows)
                for (a, t, x), (b, u, y) in zip(*pair):
                    if a != b:
                        continue
                    same.update(
                        n=1,
                        before=t,
                        after=u,
                        chain_diff=y - x,
                        repeat_diff=int(y > 1) - int(x > 1),
                    )
                    if t == u:
                        same.update(
                            matched=1,
                            matched_chain_diff=y - x,
                            matched_repeat_diff=int(y > 1) - int(x > 1),
                        )
        for v in version:
            x = ref[role]["policies"]["V9." + v]
            if any(
                d[v, "all"][a] != x.get(b, 0)
                for a, b in [
                    ("n", "encounters"),
                    ("active", "connected_turns"),
                    ("turns", "turns"),
                    ("repeat", "repeated"),
                    ("capped", "capped"),
                ]
            ):
                raise ValueError("different boss counts")
        durations[role] = {
            "matched": dict(same),
            **{f"V9.{v} {j}": dict(x) for (v, j), x in d.items()},
        }
    (root / "duration.json").write_text(json.dumps(durations, indent=2) + "\n")
    keys = (
        "wins_with_play",
        "wins_participating",
        "plays",
        "participating",
        "manual",
        "manual_participating",
        "first",
        "middle",
        "last",
    )
    with (root / "participation.csv").open("w", newline="") as f:
        output = csv.writer(f, lineterminator="\n")
        output.writerow(["policy", "role", "card", *keys])
        for row, c in sorted(table.items()):
            output.writerow([*row, *(c[k] for k in keys)])


def summarize_silent(root, label):
    """Join different observation windows without inferring one from another."""
    observer = json.loads((root / "Silent-decks.json").read_text())
    if (observer["policy"], observer["role"], observer["starts"]) != (
        label,
        "Silent",
        96,
    ):
        raise ValueError("unexpected observer panel")
    records = defaultdict(dict)

    def rows(file):
        with (root / file).open() as f:
            for row in csv.DictReader(f):
                if row["role"] == "Silent" and row["policy"] == label:
                    if int(row.get("starts", 96)) != 96:
                        raise ValueError("unexpected panel size")
                    yield row

    selections = (
        "offers_runs",
        "offers",
        "taken_runs",
        "taken",
        "taken_and_manual_runs",
    )
    changes = (
        "additions_runs",
        "additions",
        "after_transform_deck_card",
        "after_shop_buy_card",
        "manual_plays_runs",
        "manual_plays",
    )
    late = ("manual", "later_draw")
    won = ("manual", "manual_participating")
    for row in rows("usage.csv"):
        records[row["card"]].update({"reward_" + k: int(row[k]) for k in selections})
    for card, counts in observer["cards"].items():
        records[card].update({"run_" + k: counts.get(k, 0) for k in changes})
    for row in rows("after.csv"):
        records[row["card"]].update({"boss_" + k: int(row[k]) for k in late})
    for row in rows("participation.csv"):
        records[row["card"]].update({"won_boss_" + k: int(row[k]) for k in won})
    columns = [
        prefix + k
        for prefix, fields in (
            ("reward_", selections),
            ("run_", changes),
            ("boss_", late),
            ("won_boss_", won),
        )
        for k in fields
    ]
    lines = []
    for name, record in sorted(records.items()):
        c = Counter(record)
        if not (
            c["reward_offers"]
            >= c["reward_taken"]
            >= c["reward_taken_runs"]
            >= c["reward_taken_and_manual_runs"]
            and c["run_manual_plays"]
            >= c["boss_manual"]
            >= c["won_boss_manual"]
            >= c["won_boss_manual_participating"]
            and c["boss_manual"] >= c["boss_later_draw"]
        ):
            raise ValueError(f"inconsistent counts for {name}")
        lines.append([label, "Silent", 96, name, *(c[k] for k in columns)])
    if not all(any(name in r for r in records.values()) for name in columns):
        raise ValueError("missing observation window")
    with (root / "Silent-windows.csv").open("w", newline="") as dest:
        out = csv.writer(dest, lineterminator="\n")
        out.writerow(["policy", "role", "starts", "card", *columns])
        out.writerows(lines)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--trial", choices=("31", "32", "33", "34", "35"), required=True
    )
    trial = parser.parse_args().trial
    audit({"31": "29", "32": "31", "33": "32", "34": "33", "35": "34"}[trial], trial)
    folder = Path("runs/v9" + trial)
    if (folder / "Silent-decks.json").is_file():
        summarize_silent(folder, "V9." + trial)
