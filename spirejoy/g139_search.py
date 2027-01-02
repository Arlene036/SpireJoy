"""Counterfactual combat decisions under identical guard histories; no test labels."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import g138_bank as bank
import g139_play as play
from g26_eval import encode
from g53_screen import execute
from g56_policy import offset
from g128_data import thaw
from g129_startup import softmax
from g134_diagnostics import aggregate
from v8_collect import digest
from v9_data import decode


def score(key, h, s, prefix, ref, check):
    cmd, env = play.settings(key, h, s, False)
    env.update(
        SPIRE_STREAM=str(bank.STREAM), SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(prefix)
    )
    if check:
        env["SPIRE_CHECK51"] = "1"
    with TemporaryDirectory() as tmp:
        dst = Path(tmp) / "log"
        cmd[5:7] = ["trace-cal", dst]
        start = perf_counter()
        g = json.loads(execute(cmd, env).stdout)
        elapsed = perf_counter() - start
        r = next(x for x in decode(dst) if x["index"] == len(prefix))
    if g["trace54"][: len(prefix)] != prefix or g["restart62"] != len(prefix):
        raise ValueError("prefix mismatch")
    for field in (
        "cat",
        "cont",
        "sec",
        "cls_kind",
        "cls_tok",
        "tok_flags",
        "pool_tok",
        "pool_vid",
        "pool_w",
        "n_classes",
        "dtype",
    ):
        if not np.array_equal(ref[field], r[field]):
            raise ValueError(("different input", field))
    p = next(x for x in g["probes51"] if x[0] == len(prefix))
    z = r["logits"].astype(float)
    return z, z - offset(p[5]) / 0.30, elapsed, len(g["probes51"])


def one(task):
    job, sha = task
    _, h, s = job
    path = bank.path(job)
    if digest(path) != sha:
        raise ValueError("hold data changed")
    menus = [m for m in bank.read(path)["menus"] if m["role"] == "combat"]
    if not menus:
        return
    (m,) = menus
    ref = thaw(m["row"])
    cmd, env = bank.prev.settings("guard", h, s, False)
    env.update(SPIRE_STREAM=str(bank.STREAM), SPIRE_TRAIL54="1")
    b = json.loads(execute(cmd, env).stdout)
    j = m["index"]
    prefix = b["trace54"][:j]
    old = next(x for x in b["probes51"] if x[0] == j)
    check = s % 32 == 0
    keys = ("local", "bridge") if s % 2 else ("bridge", "local")
    a = {k: score(k, h, s, prefix, ref, check) for k in keys}
    x, z, t, n = a["local"]
    y, w, u, l = a["bridge"]
    if not np.allclose(z, w, atol=6e-6, rtol=0) or not np.allclose(
        x - z, offset(old[5]) / 0.30, atol=6e-6, rtol=0
    ):
        raise ValueError("non-search scores changed")
    p, r = softmax(x), softmax(y)
    q = np.mean(m["values"], axis=0)
    result = {
        "switch": int(x.argmax() != y.argmax()),
        "tv": float(abs(p - r).sum() / 2),
        "clear": float((r - p) @ q[:, 0]),
        "quality": float((r - p) @ q[:, 8]),
        "win": float((r - p) @ q[:, 6]),
        "actions": len(x),
        "blind_check": int(check),
    }
    return h, s, result, ([] if check else [t, n, u, l])


def run(n):
    idx = json.loads(bank.mark("hold").read_text())
    if idx["source"] != bank.source():
        raise ValueError("hold sample mismatch")
    tasks = list(zip(bank.jobs("hold"), idx["hashes"], strict=True))
    with ProcessPoolExecutor(n) as pool:
        rows = list(filter(None, pool.map(one, tasks)))
    groups = defaultdict(list)
    for h, s, r, _ in rows:
        groups[h].append((s, r))
    times = np.array([v for _, _, _, v in rows if v])
    sample = times.sum(0).tolist()
    out = {
        "source": {
            str(x): digest(Path(x))
            for x in (
                "g139_search.py",
                "g139_play.py",
                "g139_runner.py",
                "g138_bank.py",
                "g56_policy.py",
                bank.mark("hold"),
                play.BIN,
            )
        },
        "actors": {k: play.stamp(k) for k in ("local", "bridge")},
        "totals": dict(
            zip(
                ("old_seconds", "old_probes", "new_seconds", "new_probes"),
                sample,
                strict=True,
            )
        ),
        "n_timed": len(times),
        "groups": {k: aggregate(v) for k, v in groups.items()},
    }
    print(encode(out["groups"]))
    Path("results/graph139-search.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
