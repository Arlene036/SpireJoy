"""Compare A-B-C-D to A-B-A-B using the control's exact first two updates."""

import fcntl
import json
import math
import shutil
from time import monotonic

import torch

from v8_model import read_policy
from v9_collect import ROLES, ROOT, digest, weights
from v9_run import done
from v9_usage import run as usage
from v95_transfer import ARCHIVE
from v95_transfer import audit as transfer
from v97_audit import run as exposure
from v98_pooled import run as pooled
from v98_run import SOURCE, assess, train
from v98_scale import run as scale
from v910_boss import evaluate as boss_eval
from v910_collect import BLOCK, SECOND
from v911_audit import run as motion
from v913_collect import MODE, SIM
from v913_run import check_data
from v914_run import OUT as PREV
from v914_run import verify as verify_control
from v915_layers import run as layers
from v921_collect import FRESH, ORIGINAL, OUT, coverage, schedule

NAME = "V9.21"
MODEL = OUT / "V9"
CONTROL = PREV / "V9"
PANELS = {
    "A": (ORIGINAL / "A", BLOCK),
    "B": (ORIGINAL / "B", SECOND),
    **{k: (OUT / k, s) for k, s in FRESH.items()},
}


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check_fresh(key):
    folder, block = PANELS[key]
    records, menus = schedule(key)
    path = folder / "train/config.json"
    meta = json.loads((folder / "collected.json").read_text())
    expected = [
        MODE,
        digest(SIM),
        *map(digest, weights(SOURCE)),
        list(block),
        [[r, s, menus[r, s]] for s in block for r in ROLES],
    ]
    if meta["config"] != digest(path) or json.loads(path.read_text()) != expected:
        raise ValueError("changed rollout schedule")
    tasks = [(r, s, folder / "train" / f"{r}-{s}.gz") for s in block for r in ROLES]
    if coverage(tasks, records, menus) != meta["coverage"]:
        raise ValueError("rollout replay mismatch")


def copy_prefix():
    # Keep the control immutable. Resume from its exact optimizer state after B.
    for sub in ("epoch1", "epoch2"):
        src, dst = PREV / sub, OUT / sub
        if not done(src):
            raise ValueError("missing prefix")
        if not dst.exists():
            tmp = dst.with_name(sub + ".copy")
            shutil.copytree(src, tmp, dirs_exist_ok=True)
            tmp.replace(dst)
        for name in ("joint.pt", "build.e2ew", "combat.e2ew", "summary.json"):
            if digest(src / name) != digest(dst / name):
                raise ValueError("mismatched prefix")


def verify_budget(base, trial, label, coverage_by_role):
    for key in (
        "alpha",
        "rank_alpha",
        "source",
        "calibration",
        "build_lam",
        "fix_spread",
        "epoch",
        "pair_selector",
        "suffix_temperature",
        "all_suffix_rewards",
        "build_head_lr_multiplier",
        "boss_pool",
        "tail",
        "fixed_bias",
        "training_A",
        "pairs_A",
    ):
        if trial[key] != base[key]:
            raise ValueError(f"changed control setting {key}")
    if trial["batch"] != label or any(
        trial.get(key)
        for key in (
            "relative_rank",
            "private_rank",
            "confirmation_sha256",
            "diagnostic_rank",
            "reward_spread",
            "reset_build_momentum",
            "build_block_lr_multiplier",
        )
    ):
        raise ValueError("unexpected treatment")
    roll = trial["training"]
    if (
        not math.isclose(trial["ppo"]["weight"], 4096, abs_tol=1e-3)
        or any(roll[r + "_starts"] != 8 for r in ROLES)
        or roll["suffixes"] != 4 * roll["options"]
        or roll["suffixes"] != sum(v["suffixes"] for v in coverage_by_role.values())
        or trial["ppo"]["heated_draws"]
        != sum(v["decisions"] for v in coverage_by_role.values())
        or trial["ranking"]["menus"] != roll["menus"]
        or trial["gradient"]["coef"] <= 0
    ):
        raise ValueError("changed joint budget or missing data")


def verify():
    parent = SOURCE
    stats = {}
    rows = {}
    for n, (label, (folder, _)) in enumerate(PANELS.items(), 1):
        sub = f"epoch{n}" if n < 4 else "V9"
        if not done(OUT / sub) or not done(PREV / sub):
            raise ValueError("incomplete comparison")
        base, trial = [
            json.loads((d / sub / "summary.json").read_text()) for d in (PREV, OUT)
        ]
        if trial["parent"] != list(map(digest, weights(parent))) or trial["epoch"] != n:
            raise ValueError("broken lineage")
        meta = json.loads((folder / "collected.json").read_text())
        verify_budget(base, trial, label, meta["coverage"])
        stats[label] = trial["training"]
        if n > 2 and trial["training_blocks"] != stats:
            raise ValueError("changed training records")
        rows[label] = {
            "training": stats[label],
            "coverage": meta["coverage"],
            "pairs": trial["ranking"]["pairs"],
            "weight": trial["ppo"]["weight"],
        }
        parent = OUT / sub
    return rows


@torch.no_grad()
def diagnostics(rows):
    nets = [read_policy(weights(p)[0])[0].eval() for p in (CONTROL, MODEL)]
    result = {}
    for label, (folder, block) in PANELS.items():
        dest = OUT if label == "A" else OUT / ("block" + label)
        dest.mkdir(exist_ok=True)
        if not (dest / "audit.json").exists():
            exposure(MODEL, CONTROL, dest, folder=folder, block=block)
        result[label] = transfer(
            folder / "train",
            nets,
            True,
            expected_mode=MODE,
            block=block,
            boss_pool="mean",
        )
        if sum(r["pairs"] for r in result[label].values()) != rows[label]["pairs"]:
            raise ValueError("ranking counts disagree")
    starts = [s for _, block in PANELS.values() for s in block]
    result["historical_disjoint"] = transfer(
        ARCHIVE / "train", nets, False, block=starts, boss_pool="mean"
    )
    write(OUT / "transfer.json", result)


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    with (
        (OUT / "fit.lock").open("a") as lock,
        (OUT / "collect.lock").open("a") as reader,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("Waiting for both reserved training panels", flush=True)
        fcntl.flock(reader, fcntl.LOCK_SH)
        if not all((OUT / k / "collected.json").is_file() for k in FRESH):
            raise ValueError("incomplete collection")
        verify_control()
        copy_prefix()
        if not done(MODEL):
            start = monotonic()
            check_data()
            for k in FRESH:
                check_fresh(k)
            print("verification seconds", monotonic() - start, flush=True)
            start = monotonic()
            train(
                out=OUT,
                fix_spread=True,
                alternate=(SECOND, None),
                second_folder=ORIGINAL / "B",
                boss_pool="mean",
                tail=True,
                fixed_bias=True,
                rollout_folder=ORIGINAL,
                fresh_batches={k: PANELS[k] for k in FRESH},
            )
            print("training seconds", monotonic() - start, flush=True)
        rows = verify()
        write(OUT / "blocks.json", rows)
        if not (OUT / "complete").exists():
            start = monotonic()
            if not (OUT / "audit.json").exists():
                assess(
                    out=OUT,
                    prev=PREV,
                    name=NAME,
                    anchor="V9.14",
                    rollout_folder=ORIGINAL,
                )
            scale(CONTROL, MODEL, OUT, NAME)
            pooled(OUT, CONTROL, MODEL, "V9.14", NAME)
            table = json.loads((ROOT / "calibration.json").read_text())
            write(
                OUT / "boss.json",
                {"evaluation": boss_eval(table, OUT, MODEL, CONTROL, NAME, "V9.14")},
            )
            diagnostics(rows)
            motion(OUT, CONTROL, MODEL, NAME)
            print("assessment seconds", monotonic() - start, flush=True)
            (OUT / "complete").write_text("ok\n")
        if not (OUT / "usage.complete").exists():
            usage(OUT, NAME, PREV, "V9.14")
            write(OUT / "layers.json", layers(PREV, OUT))
            (OUT / "usage.complete").write_text("ok\n")


if __name__ == "__main__":
    main()
