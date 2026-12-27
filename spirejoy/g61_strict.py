"""Supplementary matched-budget run with no progress or local credit in PPO."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, encode, identity
from g26_train import checkpoint
from g27_train import update
from g56_train import collect
from g59_policy import END as INITIAL
from g59_policy import info, path
from g60_policy import START as EARLY
from g60_rows import policy
from g61_policy import BASE, END, FIRST, START, hashes
from v8_collect import digest

ROOT = BASE / "strict"


def inputs():
    return {
        "ancestors": hashes(),
        "script": digest(Path(__file__)),
        "prefix": info("strict")["tensors"][str(INITIAL)],
    }


def jobs(folder, i):
    if not INITIAL <= i < END:
        raise ValueError(i)
    start = EARLY + 8 * (i - INITIAL) if i < FIRST else START + 8 * (i - FIRST)
    return [
        (
            folder,
            hero,
            start + j,
            stream,
            "unit",
            {0: "10", 2: "1,2"}.get(j % 4) if stream == 1 else None,
        )
        for j in range(8)
        for hero in HEROES
        for stream in (1, 2)
    ]


def main(n, part="all"):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = inputs()
    actor = policy("unit")
    begin, stop = {
        "all": (INITIAL, END),
        "first": (INITIAL, FIRST),
        "last": (FIRST, END),
    }[part]
    parent = path("strict") if begin == INITIAL else BASE / "sparse" / f"step{FIRST}"
    actor.load_state_dict(torch.load(parent / "scratch.pt", weights_only=True))
    ROOT.mkdir(parents=True, exist_ok=part != "all")
    if checkpoint(
        actor, ROOT / (f"step{INITIAL}" if begin == INITIAL else "resume")
    ) != identity(parent):
        raise ValueError("initial weight drift")
    log_file = ROOT / (part + ".jsonl")
    with ThreadPoolExecutor(n) as pool, log_file.open("x") as log:
        for i in range(begin, stop):
            if i in (INITIAL, FIRST):
                opt = torch.optim.Adam(
                    [p for p in actor.parameters() if p.requires_grad],
                    lr=0.00065,
                    eps=1e-6,
                )
            initial = actor.export(ROOT / ("current" + part))
            # No encounter term. Use the terminal-only collector, which accepts
            # sparse combat IDs and checks all probe and fork identities.
            batch = [
                (*j[:4], "guard", j[5]) for j in jobs(ROOT / ("current" + part), i)
            ]
            data = list(pool.map(collect, batch))
            stats = update(actor, opt, data, "joint")
            stats.update(
                step=i + 1,
                start=initial,
                won=sum(x["won"] for x, _ in data),
                total=len(data),
                caps=sum(x["cap"] + x["branch_cap"] for x, _ in data),
            )
            print(encode(stats), file=log, flush=True)
            if (i + 1) % 8 == 0:
                print(i + 1, stats["steps"], stats["maxerr"], flush=True)
            if i + 1 in (FIRST, END):
                checkpoint(actor, ROOT / f"step{i + 1}")
    if src != inputs():
        raise ValueError("source drift")
    (ROOT / (part + ".source")).write_text(encode(src))
    if part == "all":
        merge(False)


def merge(split=True):
    src = inputs()
    parts = ["first", "last"] if split else ["all"]
    if any(
        json.loads((ROOT / (part + ".source")).read_text()) != src for part in parts
    ):
        raise ValueError("mismatched source")
    if split and (
        identity(ROOT / "resume") != identity(ROOT / f"step{FIRST}")
        or digest(ROOT / "resume" / "scratch.pt")
        != digest(ROOT / f"step{FIRST}" / "scratch.pt")
    ):
        raise ValueError("failed to reproduce checkpoint")
    data = b"".join((ROOT / (part + ".jsonl")).read_bytes() for part in parts)
    if [json.loads(r)["step"] for r in data.splitlines()] != list(
        range(INITIAL + 1, END + 1)
    ):
        raise ValueError("training gap")
    (ROOT / "train.jsonl").write_bytes(data)
    result = {
        "source": src,
        "history": digest(ROOT / "train.jsonl"),
        "tensors": {
            str(i): digest(ROOT / f"step{i}" / "scratch.pt")
            for i in (INITIAL, FIRST, END)
        },
        "weights": {str(i): identity(ROOT / f"step{i}") for i in (INITIAL, FIRST, END)},
    }
    (ROOT / "training.json").write_text(encode(result))


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        main(int(sys.argv[1]), *sys.argv[2:])
