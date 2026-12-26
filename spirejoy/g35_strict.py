"""Check both random roots. Measure each stage on identical independent openings."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g35_design import OUT, TEST
from g35_eval import METRICS, lock
from g35_graph import play
from g35_report import cell, load_vocab, save
from v8_collect import digest

MODELS = {
    "random": OUT / "fresh/step0",
    "pretrain": OUT / "fresh/step64",
    "finetune": OUT / "fresh/step128",
    "victory": OUT / "victory/step128",
}


def validate(arm):
    from g35_fresh import HALF, START, STEPS, hashes

    root = OUT / arm
    initial = identity(root / "step0")
    if (
        initial
        != json.loads(Path("results/graph32-origin.json").read_text())["strict_root"]
    ):
        raise ValueError("incorrect random root")
    protocol = json.loads((root / "protocol.json").read_text())
    final = identity(root / f"step{STEPS}")
    if protocol != {
        "arm": arm,
        "initial": initial,
        "source": hashes(),
    } or final != json.loads((root / "complete.json").read_text()):
        raise ValueError("changed training inputs or outputs")
    data = list(map(json.loads, (root / "history.jsonl").read_text().splitlines()))
    if (
        len(data) != STEPS
        or not set(range(START, START + 8 * STEPS)).isdisjoint(TEST)
        or final["edges"] != initial["edges"]
    ):
        raise ValueError("invalid protocol")
    blocks = []
    for i, row in enumerate(data):
        phase = "win" if arm == "victory" else "pre" if i < HALF else "joint"
        if (
            row["step"] != i + 1
            or row["phase"] != phase
            or row["maxerr"] > 5e-4
            or any(c["cap"] for c in row["cells"].values())
            or row["start"]["edges"] != initial["edges"]
            or (i % 16 == 0 and row["start"] != identity(root / f"step{i}"))
        ):
            raise ValueError("unverified training trajectory")
    for i in (0, HALF):
        group = data[i : i + HALF]
        stats = {
            k: sum(v[k] for v in group)
            for k in (
                "changed",
                "steps",
                "sweeps",
                "options",
                "branch_wins",
                "informative",
                "distinct",
            )
        }
        blocks.append(
            dict(
                stats,
                phase=group[0]["phase"],
                error=max(r["maxerr"] for r in group),
                outcomes={
                    h: {
                        k: sum(row["cells"][h][k] for row in group)
                        for k in group[0]["cells"][h]
                    }
                    for h in HEROES
                },
            )
        )
    return {"protocol": protocol, "blocks": blocks}


def read(key):
    rows = list(map(json.loads, (OUT / f"strict-{key}.jsonl").read_text().splitlines()))
    if [(r["hero"], r["opening"]) for r in rows] != [
        (h, s) for h in HEROES for s in TEST
    ]:
        raise ValueError("unpaired test")
    return {h: [r for r in rows if r["hero"] == h] for h in HEROES}


def report(workers):
    train = {k: validate(k) for k in ("fresh", "victory")}
    ids = {k: identity(path) for k, path in MODELS.items()}
    vocab = load_vocab()
    raw, cells = {}, {}
    with ThreadPoolExecutor(workers) as pool:
        for key, path in MODELS.items():
            with (OUT / f"strict-{key}.jsonl").open("w") as f:
                for h in HEROES:
                    rows = (
                        raw["random"][h]
                        if key == "victory" and ids[key] == ids["random"]
                        else pool.map(play, [(path, h, s) for s in TEST])
                    )
                    for row in rows:
                        print(encode(row), file=f)
            raw[key] = read(key)
            cells[key] = {h: cell(raw[key][h], vocab) for h in HEROES}
            print(
                key,
                [
                    (
                        h,
                        y["wins"],
                        y["act1"],
                        y["means"]["floor"],
                        y["means"]["complete_j"],
                    )
                    for h, y in cells[key].items()
                ],
                flush=True,
            )
    if ids != {k: identity(p) for k, p in MODELS.items()}:
        raise ValueError("export changed")
    paired = {
        l + "-" + r: {h: contrast(raw[l][h], raw[r][h], METRICS) for h in HEROES}
        for l, r in (
            ("pretrain", "random"),
            ("finetune", "pretrain"),
            ("finetune", "victory"),
        )
    }
    src = lock("pre")["source"]
    src.update(
        {p: digest(Path(p)) for p in ("g35_graph.py", "g35_strict.py", "g35_report.py")}
    )
    save(
        "-fresh",
        {
            "n": len(TEST),
            "training": train,
            "models": ids,
            "cells": cells,
            "paired": paired,
            "source": src,
        },
    )


if __name__ == "__main__":
    report(int(sys.argv[1]))
