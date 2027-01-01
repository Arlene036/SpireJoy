"""Outcome-selected repeatability check. Never used for model training or selection."""

import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import g121_bank as bank
from g26_eval import encode
from g121_bank import BASE, FIELDS, REPS
from g121_entries import load
from v8_collect import digest

EXTRA = 12
OUT = Path("results/graph121-extend.json")
ROOT = BASE / "more"


def run(cmd, env):
    return subprocess.run(cmd, check=True, env=env, capture_output=True, timeout=1200)


def one(job):
    part, t = job
    p = bank.path(part, t, 1)
    with (
        TemporaryDirectory() as tmp,
        patch.multiple(bank, execute=run, BASE=Path(tmp), REPS=REPS + EXTRA),
    ):
        (Path(tmp) / part).mkdir()
        bank.collect((part, t))
        dst = bank.path(part, t, 1)
        with np.load(p) as x, np.load(dst) as y:
            for k in x.files:
                a = y[k][:REPS] if k == "results" else y[k]
                if not np.array_equal(a, x[k]):
                    raise ValueError("new streams changed earlier sweeps")
            extra = y["results"][REPS:]
        np.save(ROOT / (p.stem + ".npy"), extra)
        print(part, int(extra[:, :, FIELDS.index("won")].sum()), flush=True)


def selected():
    for part in ("late", "boss"):
        for t in load(part):
            p = bank.path(part, t, 1)
            if p.is_file() and np.load(p)["results"][:, :, FIELDS.index("won")].any():
                yield part, t


def summarize():
    import torch

    from g76_train import read_net
    from g120_train import replay
    from g121_late import ARMS, folder

    torch.set_num_threads(1)
    output = {"code": digest(Path(__file__)), "extra": EXTRA, "cases": []}
    for part, t in selected():
        p = bank.path(part, t, 1)
        q = ROOT / (p.stem + ".npy")
        with np.load(p) as d:
            r = {k: v.item() if not v.ndim else v for k, v in d.items()}
        y = r["results"][:, :, FIELDS.index("won")]
        e = np.load(q)[:, :, FIELDS.index("won")]
        if e.shape != (EXTRA, y.shape[1]):
            raise ValueError("wrong streams")
        active = y.any(0)
        doc = {
            "part": part,
            "hero": t["hero"],
            "input": digest(p),
            "more": digest(q),
            "menu": len(active),
            "observed": int(y.sum()),
            "options": int(active.sum()),
            "new": int(e.sum()),
            "previous": int(e[:, active].sum()),
            "different": int(e[:, ~active].sum()),
            "repeated": int(e[:, active].any(0).sum()),
            "actors": {},
        }
        for k in ("parent", "kl", "joint", "no_win", "finals"):
            probs = replay(read_net(folder(ARMS[k])), [r], k == "parent")[0][0]
            doc["actors"][k] = {
                "mass": float(probs[active].sum()),
                "fit": float(y.mean(0) @ probs),
                "extrapolate": float(e.mean(0) @ probs),
            }
        output["cases"].append(doc)
    return output


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    if sys.argv[1] != "report":
        with ProcessPoolExecutor(int(sys.argv[1])) as pool:
            list(pool.map(one, selected()))
    OUT.write_text(encode(summarize()) + "\n")
