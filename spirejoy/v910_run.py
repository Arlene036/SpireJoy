"""ABAB versus AAAA, sharing the exact first joint update with V9.9."""

import csv
import fcntl
import json
from pathlib import Path
from time import monotonic

import torch

from v9_collect import ROLES, digest, weights
from v9_run import done
from v91_collect import verify
from v97_audit import run as audit
from v98_pooled import run as pooled
from v98_run import assess, train
from v98_scale import run as scale
from v98_support import run as support
from v99_draft import run as transfer
from v99_run import MODEL as CONTROL
from v99_run import OUT as PREV
from v910_collect import FIRST, OUT, SECOND, schedule

MODEL = OUT / "V9"


def check_collection():
    marker = OUT / "collected.json"
    if not marker.is_file():
        raise ValueError("block B collector did not finish")
    cfg = OUT / "train/config.json"
    metadata = json.loads(marker.read_text())
    if digest(cfg) != metadata["config"]:
        raise ValueError("changed block B manifest")
    records, menus = schedule()
    expected = [[r, s, menus[r, s]] for s in SECOND for r in ROLES]
    first = json.loads((FIRST / "train/config.json").read_text())
    if json.loads(cfg.read_text()) != [*first[:4], list(SECOND), expected]:
        raise ValueError("different simulation, starts or fork schedule")
    verify(
        [(r, s, OUT / "train" / f"{r}-{s}.gz") for r, s, _ in expected], records, menus
    )


def check_lineage():
    parent = PREV / "epoch1"
    if not done(parent):
        raise ValueError("shared first checkpoint missing")
    for dest, batch in [(OUT / "epoch2", "B"), (OUT / "epoch3", "A"), (MODEL, "B")]:
        if not done(dest):
            raise ValueError("incomplete training")
        info = json.loads((dest / "summary.json").read_text())
        if (
            info["parent"] != list(map(digest, weights(parent)))
            or info["batch"] != batch
            or not info["fix_spread"]
            or abs(info["ppo"]["weight"] - 4096) > 1e-3
        ):
            raise ValueError("invalid treatment or parent")
        parent = dest


def pooled_support(a, b):
    """The two frozen blocks have disjoint parent keys, so group counts add."""
    keys = (
        "natural_offers",
        "fork_menus",
        "offered",
        "offered_parents",
        "offered_menu_groups",
        "picked",
        "picked_parents",
        "picked_menu_groups",
        "picked_act1",
        "picked_act2",
        "picked_act3",
    )
    rows = []
    for r, c in sorted(set(a) | set(b)):
        x, y = a.get((r, c), {}), b.get((r, c), {})
        rows.append(
            {
                "role": r,
                "card": c,
                "A_picked_parents": int(x.get("picked_parents", 0)),
                "B_picked_parents": int(y.get("picked_parents", 0)),
                **{k: int(x.get(k, 0)) + int(y.get(k, 0)) for k in keys},
            }
        )
    return rows


def coverage():
    dest = OUT / "blockB"
    dest.mkdir(exist_ok=True)
    if not (dest / "audit.json").is_file():
        audit(MODEL, CONTROL, dest, folder=OUT, block=SECOND)
    support(out=dest, source=OUT, block=SECOND)

    def load(path):
        with path.open() as f:
            return {(row["role"], row["card"]): row for row in csv.DictReader(f)}

    rows = pooled_support(
        load(Path("results/v98-support.csv")), load(dest / "support.csv")
    )
    with (OUT / "support.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(4)
    with (
        (OUT / "fit.lock").open("w") as lock,
        (OUT / "collect.lock").open("r") as collection,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not done(CONTROL) or not (PREV / "audit.json").is_file():
            raise ValueError("missing reference")
        print("Waiting for block B collection", flush=True)
        fcntl.flock(collection, fcntl.LOCK_SH)
        check_collection()
        start = monotonic()
        if not done(MODEL):
            train(out=OUT, fix_spread=True, alternate=(SECOND, PREV / "epoch1"))
            print("training seconds", monotonic() - start, flush=True)
        check_lineage()
        start = monotonic()
        if not (OUT / "draft.json").is_file():
            transfer(CONTROL, MODEL, OUT, second=SECOND)
        if not (OUT / "audit.json").is_file():
            assess(out=OUT, prev=PREV, name="V9.10", anchor="V9.9")
        if not (OUT / "scale.json").is_file():
            scale(CONTROL, MODEL, OUT, "V9.10")
        pooled(OUT, CONTROL, MODEL, "V9.9", "V9.10")
        coverage()
        print("assessment seconds", monotonic() - start, flush=True)
        (OUT / "complete").write_text("ok\n")


if __name__ == "__main__":
    main()
