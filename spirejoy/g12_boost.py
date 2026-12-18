"""Secondary experiment on the early graph gain. Run in a separate process."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import g12_fit as trainer
from g9_collect import ROLES, ROOT, digest, write
from g12_run import ARMS, OUT, TEST, config, lock, play, protocol

GROUP = {"boost": "boost12", "bwin": "bwin12"}
CONTROL = {"boost": "joint", "bwin": "win"}
AMPLIFIED = 64.0
PLAN = OUT / "boost-protocol.json"


@contextmanager
def experiment():
    """Register independent outputs without changing the original trial manifest."""
    if set(GROUP) & (set(ARMS) | set(trainer.CONFIG)):
        raise ValueError("actor labels in use")
    old = trainer.GAIN
    try:
        trainer.GAIN = AMPLIFIED
        ARMS.update(GROUP)
        trainer.CONFIG.update({k: trainer.CONFIG[c] for k, c in CONTROL.items()})
        yield
    finally:
        for k in GROUP:
            ARMS.pop(k, None)
            trainer.CONFIG.pop(k, None)
        trainer.GAIN = old


def manifest():
    if json.loads((OUT / "protocol.json").read_text()) != protocol():
        raise ValueError("stale primary panel")
    return {
        "actors": GROUP,
        "controls": CONTROL,
        "gain": AMPLIFIED,
        "panel": TEST,
        "parent": digest(OUT / "protocol.json"),
        "code": digest(Path(__file__)),
    }


def validate():
    plan = manifest()
    if json.loads(PLAN.read_text()) != plan:
        raise ValueError("supplementary plan drift")
    training = {}
    with experiment():
        for k, actor in GROUP.items():
            d = json.loads((ROOT / actor / "summary.json").read_text())
            expected = json.loads(
                (ROOT / ARMS[CONTROL[k]] / "summary.json").read_text()
            )
            if (
                any(
                    d[f] != expected[f]
                    for f in (
                        "blind",
                        "adaptive",
                        "start",
                        "sample",
                        "sources",
                        "data",
                        "payment",
                    )
                )
                or d["gain"] != AMPLIFIED
                or config(k)["gain"] != AMPLIFIED
                or d["history"][0]["usage"] != expected["history"][0]["usage"]
                or d["history"][0]["max_log_error"] > 0.003
                or len(d["history"]) != len(expected["history"])
            ):
                raise ValueError(("gain control mismatch", k))
            training[k] = d
    return plan, training


def train():
    write(PLAN, manifest())
    with experiment():
        trainer.main(list(GROUP))


def run(jobs):
    validate()
    with experiment():
        for k in GROUP:
            lock(k)
        with ThreadPoolExecutor(jobs) as pool:
            list(
                pool.map(play, [(k, h, s) for s in TEST for k in GROUP for h in ROLES])
            )


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]))
    else:
        raise SystemExit("train | run JOBS")
