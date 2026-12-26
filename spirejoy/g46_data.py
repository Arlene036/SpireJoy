"""Relabel archived draft options on matched streams with only combat changed."""

import json
import os
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import encode
from g44_data import PRE, draft, folder, jobs, path
from g45_play import OUT as OLD
from g45_play import base, model
from g46_build import BIN
from joyrm.settled30 import evaluate
from v8_collect import digest

OUT = Path("runs/g46")
TEST = [b + i for b in (136303000, 136901000, 136503000, 136701000) for i in range(250)]
_TURN, _CHOICE = base("joint44")[2:]


def lock(tag):
    suffix = model("turn45")
    if (
        suffix
        != json.loads(Path("results/graph45.json").read_text())["locks"]["turn45"][
            "model"
        ]
    ):
        raise ValueError("different suffix")
    return {
        "runner": digest(BIN),
        "source": digest(folder(tag) / "complete.json"),
        "pre": model("parent45")["source"]["build"],
        "suffix": suffix,
        "setup": {
            f: digest(Path(f))
            for f in (
                "g46_build.py",
                "g46_data.py",
                "g44_data.py",
                "joyrm/settled30.py",
                "g45_runner.py",
                "g44_runner.py",
                "GRAPH46_PLAN.md",
            )
        },
    }


def file(job):
    return OUT / job[0] / path(job).name


def effects(g):
    v = evaluate(g, full=True)
    return [v["won"], v["joy"], v["cleared"], v["acts"]]


def replay(job, swap, entry):
    tag, h, s = job
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM="733",
        SPIRE_RELATION=str(PRE / "edges.json"),
        SPIRE_COMBAT_PANEL="1",
    )
    if tag != "train":
        env["SPIRE_REPLICA46"] = "1"
    with TemporaryDirectory(dir=OUT / tag) as tmp:
        rows = Path(tmp) / "rows"
        cmd = [BIN, PRE / "build.e2ew", PRE / "combat.e2ew", h, str(s), "sweep", rows]
        if swap:
            cmd.extend(
                [
                    "--after",
                    PRE / "build.e2ew",
                    _TURN / "combat.e2ew",
                    PRE / "build.e2ew",
                ]
            )
            env.update(
                SPIRE_TURN45=str(OLD / "tactical/model.json"),
                SPIRE_CHOICE44=str(_CHOICE),
            )
        buf = subprocess.check_output(cmd, env=env, timeout=180)
        if rows.read_bytes() != zlib.decompress(
            path(job).with_suffix(".z").read_bytes()
        ):
            raise ValueError("prefix mismatch")
    g, *branches = map(json.loads, buf.splitlines())
    if not branches or any("cap" in v for v in branches):
        raise ValueError("missing or censored draft")
    i, act, _, _, n = branches[0]["fork"]
    if [v["fork"] for v in branches] != [
        [i, act, t, a, n] for t in range(5 if tag == "train" else 9) for a in range(n)
    ]:
        raise ValueError("incomplete draft")
    r = draft(g, branches[: 5 * n])[i]
    if any(entry[str(i)][k] != r[k] for k in ("actual", "edge")):
        raise ValueError("different selected menu")
    if not swap and entry[str(i)]["returns"] != r["returns"]:
        raise ValueError("archived outcomes changed")
    outcomes = r["returns"]
    for off in range(5 * n, len(branches), n):
        outcomes.append([effects(v) for v in branches[off : off + n]])
    return i, outcomes


def collect(job):
    tag, _, _ = job
    dst = file(job)
    if dst.exists():
        return len(json.loads(dst.read_text())["new"][0])
    meta = json.loads(path(job).read_text())
    if digest(path(job).with_suffix(".z")) != meta["digest"]:
        raise ValueError("invalid tokens")
    entry = {k: v for k, v in meta["menus"].items() if v["kind"] == 10}
    if len(entry) != 1:
        raise ValueError("expected one menu")
    i, new = replay(job, True, entry)
    old = entry[str(i)]["returns"] if tag == "train" else replay(job, False, entry)[1]
    tmp = dst.with_suffix(".partial")
    tmp.write_text(encode({"index": i, "old": old, "new": new}))
    tmp.replace(dst)
    return len(new[0])


def run(tag, workers):
    tasks = jobs(tag)
    if json.loads((folder(tag) / "complete.json").read_text()) != {
        str(path(t)): digest(path(t)) for t in tasks
    }:
        raise ValueError("invalid archive")
    dest = OUT / tag
    dest.mkdir(parents=True, exist_ok=True)
    state = lock(tag)
    p = dest / "source.json"
    if p.exists() and state != json.loads(p.read_text()):
        raise ValueError("changed collector")
    p.write_text(encode(state))
    options = 0
    with ProcessPoolExecutor(workers) as pool:
        for i, n in enumerate(pool.map(collect, tasks), 1):
            options += n
            if i % 64 == 0 or i == len(tasks):
                print(tag, i, options, flush=True)
    if lock(tag) != state:
        raise ValueError("changed source")
    (dest / "complete.json").write_text(
        encode({str(file(t)): digest(file(t)) for t in tasks})
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
