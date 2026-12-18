"""Replay only the deterministic openings whose corrected greedy path diverges."""

import gzip
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from g5_memory import SIM, canonical
from g5_run import (
    EVAL,
    OUT,
    ROLES,
    check,
    digest,
    inputs,
    offsets,
    read,
    weights,
    write,
)
from g5_solo import prune
from kg_rank import rank
from kg_report import Joy16RewardModel, Pulse, load_vocab, observe_run

SOLO = SIM.with_name("solo")


def changed(g, graph, verify=False):
    for p, (index, deck, d, raw) in zip(g["picks"], g["kg"], strict=True):
        act, floor, offers, c, i = p
        k = offsets(deck, offers, graph, act, "both")
        z = rank(np.array(raw, dtype=np.float32), k, offers, False)
        if i != index or (verify and not np.allclose(k, d, rtol=0, atol=2e-6)):
            raise ValueError("record mismatch")
        if z.argmax() != c:
            return [floor, i, c, int(z.argmax())]
    return None


def summary(g, h):
    info = {k: v for k, v in g.items() if k != "kg"}
    x = observe_run(info, h, "joy16", Joy16RewardModel(), Pulse(h), load_vocab(), {})
    return {k: x[k] for k in ("wins", "high", "reward")}


def main():
    graph = prune(inputs())
    if canonical(
        json.loads(subprocess.check_output([SOLO, "--relations"]))
    ) != canonical(graph):
        raise ValueError("invalid projection")
    result = []
    src = check("both5", "both", False)
    target = OUT / "solo"
    target.mkdir(exist_ok=True)
    a, b, d = weights("both5")
    for h in ROLES:
        for s in EVAL:
            name = f"{h}-{s}.gz"
            (g,) = read(src / name)
            if not (delta := changed(g, graph)):
                continue
            raw = subprocess.check_output(
                [SOLO, a, b, h, str(s), "trace-eval", "-", "--draft", d],
                env=dict(os.environ, SPIRE_GUIDE="both"),
            )
            q = json.loads(raw)
            if changed(q, graph, True) or not any(
                p[-1] == delta[1] and p[3] == delta[3] for p in q["picks"]
            ):
                raise ValueError("different first divergence")
            (target / name).write_bytes(gzip.compress(raw, mtime=0))
            result.append(
                {
                    "role": h,
                    "before": summary(g, h),
                    "after": summary(q, h),
                }
            )
    print(result, flush=True)
    write(
        Path("results/graph5-recheck.json"),
        {"solo": digest(SOLO), "checked": len(EVAL) * 2, "replays": result},
    )


if __name__ == "__main__":
    main()
