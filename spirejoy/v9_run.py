"""Resumable local V9-3 experiment. One supervisor, one fixed final step per arm."""

import argparse
import fcntl
import json
import os
import shutil
import time
import traceback

import torch

from v9_collect import (
    CAL,
    PANEL,
    PARENT,
    ROOT,
    TEST,
    collect,
    digest,
    train_starts,
    weights,
)
from v9_progress import publish
from v9_score import main as calibrate
from v9_train import ARMS, step


def status(phase, **context):
    info = {"phase": phase, "pid": os.getpid(), "updated": time.time(), **context}
    tmp = ROOT / "status.tmp"
    tmp.write_text(json.dumps(info, indent=2))
    tmp.replace(ROOT / "status.json")
    print(info, flush=True)
    publish()


def done(path):
    if not (path / "summary.json").exists():
        return False
    summary = json.loads((path / "summary.json").read_text())
    if (
        summary["actors"] != [digest(p) for p in weights(path)]
        or not (path / "joint.pt").is_file()
    ):
        raise ValueError(f"Incomplete checkpoint {path}")
    if summary["calibration"] != digest(ROOT / "calibration.json"):
        raise ValueError("calibration changed")
    return True


def update(rep, num, arms, source, where, jobs, *, keep_rows=False):
    needed = [key for key in arms if not done(where / key)]
    if not needed:
        return
    if shutil.disk_usage(ROOT).free < 20 * 1024**3:
        raise OSError("insufficient free disk")
    data = where / ("initial" if num == 0 else arms[0] + "-data")
    started = time.time()
    progress = {"replicate": rep, "update": num + 1, "arms": needed, "started": started}
    status("rollout", **progress)
    tasks = collect(data, weights(source), train_starts(rep, num), "train", jobs)
    status("train", **progress)
    step(tasks, source, where, needed, train_starts(rep, num).start)
    if not all(done(where / key) for key in arms):
        raise ValueError("checkpoint missing")
    elapsed = time.time() - started
    with (ROOT / "times.jsonl").open("a") as f:
        print(json.dumps({**progress, "seconds": elapsed}), file=f)
    # Preserve compressed terminals and first-update diagnostics. Later state
    # matrices can be regenerated from the previous checkpoint and manifest.
    if num and not keep_rows:
        for _, _, p in tasks:
            for ext in (".bin", ".bin.h"):
                p.with_suffix(ext).unlink(missing_ok=True)
    status("checkpoint", **progress, seconds=elapsed)


def assessment(where, policy, starts, jobs):
    from v9_eval import evaluate, matched

    where.mkdir(parents=True, exist_ok=True)
    if not (where / "menus.json").exists():
        status("menu_replay", destination=str(where))
        matched(policy, where / "menus.json")
    status("paired_evaluation", destination=str(where), per_role=len(starts))
    evaluate(policy, starts, where, jobs)


def quick(args):
    # Only the first step has common gradients across the four treatments.
    # The fast experiment never extends W/P/F or chooses a winner by its score.
    from v9_audit import audit
    from v9_eval import matched, report

    parent = ROOT / "r0"
    update(0, 0, list(ARMS), PARENT, parent / "00", args.jobs)
    if args.first_only:
        return
    reference = collect(
        ROOT / "pilot" / "V8-B", weights(PARENT), PANEL, "eval", args.jobs
    )
    for num in range(4):
        where = parent / f"{num:02d}"
        if num:
            update(
                0,
                num,
                ["V9"],
                parent / f"{num - 1:02d}" / "V9",
                where,
                args.jobs,
                keep_rows=True,
            )
        if num not in (0, 3):
            continue
        dest = ROOT / f"quick-{num + 1}"
        dest.mkdir(exist_ok=True)
        if (dest / "complete").exists():
            continue
        start = time.time()
        status("menu_replay", update=num + 1)
        policy = {"V8-B": weights(PARENT), "V9": weights(where / "V9")}
        matched(policy, dest / "menus.json")
        evidence = audit(where / ("initial" if num == 0 else "V9-data"))
        (dest / "audit.json").write_text(json.dumps(evidence, indent=2))
        status("paired_evaluation", update=num + 1, per_role=len(PANEL))
        tests = collect(dest / "V9", policy["V9"], PANEL, "eval", args.jobs)
        outcomes = report({"V8-B": reference, "V9": tests}, dest / "results")
        for role, metrics in outcomes.items():
            print(role, metrics["policies"], flush=True)
        (dest / "complete").write_text(str(time.time() - start))
        status("evaluation_complete", update=num + 1, seconds=time.time() - start)


def run(args):
    torch.set_num_threads(args.threads)
    if not (ROOT / "calibration.json").exists():
        status("calibration")
        collect(ROOT / "cal", weights(PARENT), CAL, "cal", args.jobs)
    calibrate()
    if not args.full:
        return quick(args)
    for rep in range(3):
        for num in range(32):
            where = ROOT / f"r{rep}" / f"{num:02d}"
            if num == 0:
                update(rep, num, list(ARMS), PARENT, where, args.jobs)
            else:
                for key in ARMS:
                    source = where.parent / f"{num - 1:02d}" / key
                    update(rep, num, [key], source, where, args.jobs)
            if rep == 0 and num == 0:
                if args.first_only:
                    return
                if not (ROOT / "pilot" / "results.json").exists():
                    from v9_eval import REFS

                    assessment(
                        ROOT / "pilot",
                        {**REFS, **{k: weights(where / k) for k in ARMS}},
                        range(96300000, 96300048),
                        args.jobs,
                    )
    from v9_eval import REFS

    policy = {
        **REFS,
        **{
            f"{k}-r{r}": weights(ROOT / f"r{r}" / "31" / k)
            for r in range(3)
            for k in ARMS
        },
    }
    assessment(ROOT / "final", policy, TEST, args.jobs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--first-only", action="store_true")
    parser.add_argument(
        "--full", action="store_true", help="Extend to the full factorial protocol"
    )
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "supervisor.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except Exception:
            status("failed", error=traceback.format_exc()[-1400:])
            raise
        status("first_complete" if args.first_only else "complete")


if __name__ == "__main__":
    main()
