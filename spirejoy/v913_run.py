"""Paired tail exploration experiment. Use exactly the control's natural paths."""

import csv
import fcntl
import json
from pathlib import Path
from time import monotonic

import torch

from v9_collect import ROLES, digest, weights
from v9_run import done
from v97_audit import run as audit
from v98_pooled import run as pooled
from v98_run import SOURCE, assess, train
from v98_scale import run as scale
from v98_support import run as support
from v99_draft import run as transfer
from v910_boss import run as bosses
from v910_collect import SECOND
from v910_run import pooled_support
from v911_audit import run as motion
from v911_run import MODEL as CONTROL
from v911_run import OUT as PREV
from v911_run import verify as verify_control
from v913_collect import MODE, OUT, PANELS, SIM, check, reference

MODEL = OUT / "V9"


def compare(before, after):
    if (
        before.get("tail")
        or after.get("tail") is not True
        or after.get("reset_build_momentum")
    ):
        raise ValueError("unexpected exploration or optimizer treatment")
    for key in (
        "alpha",
        "rank_alpha",
        "source",
        "calibration",
        "build_lam",
        "fix_spread",
        "epoch",
        "batch",
        "pair_selector",
        "suffix_temperature",
        "all_suffix_rewards",
        "build_head_lr_multiplier",
        "boss_pool",
    ):
        if before[key] != after[key]:
            raise ValueError(f"different setting {key}")
    for key in (
        "menus",
        "options",
        "suffixes",
        *(r + suffix for r in ROLES for suffix in ("_starts", "_natural_wins", "_J")),
    ):
        if before["training"][key] != after["training"][key]:
            raise ValueError(f"changed natural data or intervention budget {key}")
    if abs(before["ppo"]["weight"] - after["ppo"]["weight"]) > 1e-3:
        raise ValueError("changed PPO weight")


def check_data():
    for label, folder, block in PANELS:
        trial = OUT / label
        menus = reference(folder, block)
        cfg = trial / "train/config.json"
        meta = json.loads((trial / "collected.json").read_text())
        expected = [
            MODE,
            digest(SIM),
            *map(digest, weights(SOURCE)),
            list(block),
            [[r, s, menus[r, s]] for s in block for r in ROLES],
        ]
        if (
            meta["config"] != digest(cfg)
            or meta["reference"] != digest(folder / "train/config.json")
            or json.loads(cfg.read_text()) != expected
        ):
            raise ValueError("changed menu schedule")
        tasks = [(r, s, trial / "train" / f"{r}-{s}.gz") for s in block for r in ROLES]
        if check(folder, block, tasks, menus) != meta["coverage"]:
            raise ValueError("changed continuation replay")


def verify():
    parent = SOURCE
    for epoch in range(1, 5):
        sub = f"epoch{epoch}" if epoch < 4 else "V9"
        before, after = PREV / sub, OUT / sub
        if not done(before) or not done(after):
            raise ValueError("missing checkpoint")
        a, b = [json.loads((x / "summary.json").read_text()) for x in (before, after)]
        if b["epoch"] != epoch or b["parent"] != list(map(digest, weights(parent))):
            raise ValueError("bad checkpoint lineage")
        compare(a, b)
        meta = json.loads((OUT / b["batch"] / "collected.json").read_text())
        if b["ppo"]["heated_draws"] != sum(
            x["decisions"] for x in meta["coverage"].values()
        ):
            raise ValueError("lost autonomous card rewards")
        parent = after


def counts(rows):
    return {
        r: {
            "offered": sum(int(row["offered"]) > 0 for row in rows if row["role"] == r),
            "picked": sum(int(row["picked"]) > 0 for row in rows if row["role"] == r),
            "picked_multiple_parents": sum(
                int(row["picked_parents"]) > 1 for row in rows if row["role"] == r
            ),
            "picked_multiple_menus": sum(
                int(row["picked_menu_groups"]) > 1 for row in rows if row["role"] == r
            ),
        }
        for r in ROLES
    }


def coverage():
    panels = []
    for key, _, block in PANELS:
        src = OUT / key
        dest = OUT if key == "A" else OUT / "blockB"
        dest.mkdir(exist_ok=True)
        if not (dest / "audit.json").is_file():
            audit(MODEL, CONTROL, dest, folder=src, block=block)
        support(out=dest, source=src, block=block)
        with (dest / "support.csv").open() as f:
            panels.append({(r["role"], r["card"]): r for r in csv.DictReader(f)})
    rows = pooled_support(*panels)
    with (OUT / "combined.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with Path("results/v910-support.csv").open() as f:
        ctrl = list(csv.DictReader(f))
    summary = {"V9.11": counts(ctrl), "V9.13": counts(rows)}
    (OUT / "combined.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    torch.set_num_threads(4)
    with (
        (OUT / "fit.lock").open("w") as lock,
        (OUT / "collect.lock").open("r") as collector,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "complete").is_file():
            verify()
            return
        if not (PREV / "complete").is_file():
            raise ValueError("missing control")
        print("Waiting for the two collection panels", flush=True)
        fcntl.flock(collector, fcntl.LOCK_SH)
        check_data()
        verify_control()
        start = monotonic()
        if not done(MODEL):
            train(
                out=OUT,
                fix_spread=True,
                alternate=(SECOND, None),
                second_folder=OUT / "B",
                boss_pool="mean",
                tail=True,
            )
            print("training seconds", monotonic() - start, flush=True)
        verify()
        start = monotonic()
        if not (OUT / "mean-draft.json").exists():
            transfer(
                CONTROL,
                MODEL,
                OUT,
                second=SECOND,
                second_folder=OUT / "B",
                boss_pool="mean",
                tail=True,
            )
        if not (OUT / "audit.json").is_file():
            assess(out=OUT, prev=PREV, name="V9.13", anchor="V9.11")
        if not (OUT / "scale.json").exists():
            scale(CONTROL, MODEL, OUT, "V9.13")
        pooled(OUT, CONTROL, MODEL, "V9.11", "V9.13")
        bosses(OUT, MODEL, CONTROL, "V9.13", "V9.11", first=OUT / "A", second=OUT / "B")
        coverage()
        motion(OUT, CONTROL, MODEL, "V9.13")
        print("assessment seconds", monotonic() - start, flush=True)
        (OUT / "complete").write_text("ok\n")


if __name__ == "__main__":
    main()
