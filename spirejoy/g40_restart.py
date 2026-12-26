"""Check both random roots. Measure each stage on identical independent openings."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g39_play import BIN
from g40_design import OUT as ROOT
from g40_design import RETEST, TEST
from g40_eval import METRICS, POLICIES, jobs, replay
from g40_report import cell, load_vocab, save
from v8_collect import digest

OUT = ROOT / "restart"
NEW = {
    "random40": OUT / "victory/step192",
    "joy40": OUT / "fresh/step64",
    "mid40": OUT / "fresh/step128",
    "two40": OUT / "fresh/step192",
}


def validate(arm):
    from g40_fresh import PRETRAIN, START, STEPS, hashes

    root = OUT / arm
    initial = identity(root / "step0")
    if initial != identity(OUT / "fresh/step0") or initial == identity(
        POLICIES["root"]
    ):
        raise ValueError("wrong random start")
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
        or not set(range(START, START + 8 * STEPS)).isdisjoint(TEST + RETEST)
        or final["edges"] != initial["edges"]
    ):
        raise ValueError("invalid protocol")
    blocks = []
    for i, row in enumerate(data):
        phase = "win" if arm == "victory" else "pre" if i < PRETRAIN else "joint"
        if (
            row["step"] != i + 1
            or row["phase"] != phase
            or row["maxerr"] > 5e-4
            or any(c["cap"] for c in row["cells"].values())
            or row["start"]["edges"] != initial["edges"]
            or (i % 16 == 0 and row["start"] != identity(root / f"step{i}"))
        ):
            raise ValueError("unverified training trajectory")
    for i in range(0, STEPS, PRETRAIN):
        group = data[i : i + PRETRAIN]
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


def fingerprint(k):
    return {
        "model": identity(NEW[k]),
        "runner": digest(BIN),
        "code": {
            p: digest(Path(p))
            for p in (
                "g40_eval.py",
                "g40_restart.py",
                "joyrm/finish39.py",
                "g39_play.py",
            )
        },
    }


def read(k):
    path = OUT / f"{k}.jsonl"
    with path.open() as f:
        header = json.loads(next(f))
        records = list(map(json.loads, f))
    if header != fingerprint(k) or [
        (k, r["hero"], r["opening"]) for r in records
    ] != jobs(k, False) + jobs(k, True):
        raise ValueError("different restart evaluation")
    return {h: [r for r in records if r["hero"] == h] for h in HEROES}


def play(k, n):
    if k not in NEW or k in POLICIES:
        raise ValueError(k)
    path = OUT / f"{k}.jsonl"
    if path.exists():
        read(k)
        return
    header = fingerprint(k)
    tmp = path.with_suffix(".partial")
    POLICIES[k] = NEW[k]
    try:
        with ThreadPoolExecutor(n) as pool, tmp.open("w") as f:
            print(encode(header), file=f)
            for i, v in enumerate(pool.map(replay, jobs(k, False) + jobs(k, True)), 1):
                print(encode(v), file=f)
                if i % 1000 == 0:
                    print(k, i, flush=True)
        if header != fingerprint(k):
            raise ValueError("changed policy")
        tmp.replace(path)
    finally:
        del POLICIES[k]


def report():
    import torch

    from g26_model import Scratch
    from g27_graph import COEFS
    from g35_stage_audit import deltas, state
    from g40_fresh import SEED

    torch.set_num_threads(1)
    model = Scratch(seed=SEED)
    model.edges.requires_grad_(False)
    model.edges.copy_(torch.tensor(COEFS["strong"]))
    initial = model.state_dict()
    for p in ("fresh", "victory"):
        ref = state(OUT / p / "step0")
        if set(initial) != set(ref) or any(
            not torch.equal(w, ref[name]) for name, w in initial.items()
        ):
            raise ValueError("different initial weights")
    params = {k for k, p in model.named_parameters() if p.requires_grad}
    training = {k: validate(k) for k in ("fresh", "victory")}
    inputs = {k: fingerprint(k) for k in NEW}
    changes = {
        k: deltas(
            state(NEW["joy40"])
            if k == "mid40"
            else state(NEW["mid40"])
            if k == "two40"
            else initial,
            state(v),
            params,
        )
        for k, v in NEW.items()
    }
    raw = {k: read(k) for k in NEW}
    vocab = load_vocab()
    cells = {k: {h: cell(rs, vocab) for h, rs in d.items()} for k, d in raw.items()}
    pairs = {
        a + "-" + b: {h: contrast(raw[a][h], raw[b][h], METRICS) for h in HEROES}
        for a, b in (
            ("mid40", "joy40"),
            ("two40", "mid40"),
            ("two40", "joy40"),
            ("joy40", "random40"),
            ("two40", "random40"),
        )
    }
    save(
        "-restart",
        {
            "train": training,
            "locks": inputs,
            "parameters": changes,
            "cells": cells,
            "paired": pairs,
        },
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        for k in sys.argv[2:]:
            play(k, int(sys.argv[1]))
