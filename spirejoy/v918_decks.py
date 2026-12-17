"""Observe all natural starts of a frozen role. Export counters only, never train."""

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from v9_collect import ROLES, digest, read, weights


def record(additions, plays):
    result = defaultdict(Counter)
    for kind, added in additions:
        for raw, n in added.items():
            key = raw.removesuffix("_CARD")
            result[key]["additions"] += n
            result[key]["after_" + kind] += n
    for raw in plays:
        result[raw.removesuffix("_CARD")]["manual_plays"] += 1
    for row in result.values():
        row.update({k + "_runs": 1 for k in list(row)})
    return result


def observe(game, lines):
    if game["start"] or "fork" in game or len(lines) != game["end"]:
        raise ValueError("expected a full unbranched trajectory")
    additions = []
    plays = []
    last, action = None, None
    for ix, line in enumerate(lines):
        row = json.loads(line)
        if row["ix"] != ix:
            raise ValueError("missing observation")
        deck = Counter(row["deck"])
        if last is not None and deck != last:
            additions.append((action, deck - last))
        if row["played"] is not None:
            plays.append(row["played"])
        last, action = deck, row["action"]
    if last is not None:
        additions.append((action, Counter(k for k, _ in game["deck"]) - last))
    return record(additions, plays)


def run(root, version, role, observer, jobs):
    actor = weights(root / "V9")
    signature = list(map(digest, actor))
    if (
        not (root / "usage.complete").is_file()
        or signature != json.loads((root / "V9/summary.json").read_text())["actors"]
    ):
        raise ValueError("requires frozen model and completed usage audit")
    tasks = []
    for folder in (root / "eval", root / "repeat" / version):
        cfg = json.loads((folder / "config.json").read_text())
        if cfg[0] != "eval" or cfg[2:4] != signature or len(cfg[4]) != 48:
            raise ValueError("invalid natural panel")
        tasks.extend((s, folder / f"{role}-{s}.gz") for s in cfg[4])
    if len({s for s, _ in tasks}) != 96:
        raise ValueError("duplicate evaluation start")

    def replay(task):
        seed, path = task
        (original,) = read(path)
        proc = subprocess.run(
            [observer, *actor, role, str(seed), "observe", "-"],
            capture_output=True,
            check=True,
        )
        if json.loads(proc.stdout) != original:
            raise ValueError("greedy replay differs from original")
        return observe(original, proc.stderr.splitlines())

    totals = defaultdict(Counter)
    with ThreadPoolExecutor(jobs) as pool:
        for rows in pool.map(replay, tasks):
            for card, row in rows.items():
                totals[card].update(row)
    return {"role": role, "policy": version, "starts": len(tasks), "cards": totals}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("version")
    cli.add_argument("role", choices=ROLES)
    cli.add_argument("observer", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    data = run(**vars(args))
    dest = args.root / f"{args.role}-decks.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(dest)
