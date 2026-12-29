"""Training-only resampling of endgames. Prefix actions never label a target."""

import gzip
import json
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g82_schedule import PLAN
from g85_play import PRE, TEST
from g85_reach import SEARCH, build
from v8_collect import digest

FROZEN = Path("results/graph85-plan.json.gz")
INDEX = Path("results/graph85-bank.json")


def locate(row):
    path = row["best"]
    gates = path["gates"]
    actions = path["actions"]
    floor = next(i for i, a, *_ in gates if a == 3)
    entrances = [i for i, a, _, _, room in gates if a == 3 and room == "boss"]
    if not entrances:
        return None
    last = entrances[-1]
    menus = [
        j
        for j in range(floor, entrances[0])
        if actions[j][0] == 10 and actions[j][2] > 1
    ]
    choices = [
        j
        for j in range(last, len(actions))
        if actions[j][0] in (1, 2) and actions[j][2] > 1
    ]
    if not choices or not menus:
        return None
    return row["opening"], actions, menus[-2:], choices[-32:], len(entrances)


def replace(plan, rows, h, archive):
    """Alternate prior positions with the latest drafts and late boss choices."""
    all_pos = [p for r in rows if (p := locate(r))]
    deepest = [
        locate({"opening": r["opening"], "best": r})
        for r in archive
        if r["hero"] == h and r["won"]
    ]
    if not deepest or any(pos is None or pos[-1] != 2 for pos in deepest):
        raise ValueError("missing winning prefix")
    if not all_pos:
        raise ValueError("no third-act boss")
    rng = Random(8591)
    selected = {"boss": [], "late": []}
    for i, batch in enumerate(plan[PRE:]):
        if i % 2 == 0:
            continue
        j = i // 2
        for row in batch:
            if h != row[0] or row[2] not in ("lead2", "late"):
                continue
            if row[2] == "lead2":
                pool = deepest if deepest and j % 2 == 0 else all_pos
                s, actions, _, options, _ = pool[(j // 2) % len(pool)]
                ix = rng.choice(options[-(8 + 8 * (j // 8)) :])
                key = "boss"
            else:
                pool = deepest if j % 2 == 0 else all_pos
                s, actions, options, _, _ = pool[(j // 2) % len(pool)]
                ix = options[-1] if j < 16 else options[0]
                key = "late"
            row[:] = [h, s, key, actions[:ix], "10" if key == "late" else "1,2"]
            selected[key].append((s, ix))
    if any(len(items) != 32 for items in selected.values()):
        raise ValueError("wrong number of substitutions")
    return {
        "roots": len(rows),
        "trials": sum(len(r["stats"]) for r in rows),
        "reached": len(all_pos),
        "double": sum(p[-1] == 2 for p in all_pos),
        "archive_paths": len(deepest),
        "archive_openings": len({p[0] for p in deepest}),
        "won": sum(r["best"]["won"] for r in rows),
        "unique": {k: len(set(v)) for k, v in selected.items()},
    }


def generate():
    plan = json.loads(PLAN.read_text())
    rows = build(0)
    archive_path = Path("runs/g78/terminal.jsonl")
    if (
        digest(archive_path)
        != json.loads(Path("results/graph78-front.json").read_text())["bank"]
    ):
        raise ValueError("archived self-play changed")
    with archive_path.open() as f:
        next(f)
        archive = list(map(json.loads, f))
    summary = {
        h: replace(plan, [r for r in rows if r["hero"] == h], h, archive)
        for h in HEROES
    }
    zipped = gzip.compress(encode(plan).encode(), mtime=0)
    if FROZEN.exists() and gzip.decompress(zipped) != gzip.decompress(
        FROZEN.read_bytes()
    ):
        raise ValueError("changed prefix plan")
    FROZEN.write_bytes(zipped)
    INDEX.write_text(
        encode(
            {
                "source": digest(Path(__file__)),
                "orig": digest(PLAN),
                "search": digest(SEARCH),
                "archive": digest(archive_path),
                "frozen": digest(FROZEN),
                "heroes": summary,
            }
        )
        + "\n"
    )
    print(summary)


def schedule(old):
    index = json.loads(INDEX.read_text())
    if (
        index["source"] != digest(Path(__file__))
        or index["orig"] != digest(PLAN)
        or index["frozen"] != digest(FROZEN)
    ):
        raise ValueError("plan drift")
    plan = json.loads(gzip.decompress(FROZEN.read_bytes()))
    if plan[:PRE] != old[:PRE] or {x[1] for b in plan for x in b} & set(TEST):
        raise ValueError("pretrain changed or test overlap")
    if len(plan) != len(old):
        raise ValueError("wrong budget")
    for i, (b, ref) in enumerate(zip(plan, old, strict=True)):
        for x, y in zip(b, ref, strict=True):
            if x == y:
                continue
            if (
                i < PRE
                or i % 2 != 1
                or not x[3]
                or x[0] != y[0]
                or x[4] != y[4]
                or (y[2], x[2]) not in (("late", "late"), ("lead2", "boss"))
            ):
                raise ValueError("unexpected change")
    return plan, FROZEN


if __name__ == "__main__":
    generate()
    schedule(json.loads(PLAN.read_text()))
