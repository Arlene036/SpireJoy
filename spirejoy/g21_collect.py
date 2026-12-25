"""Counterbalanced paired continuations with live graph inference. No named-card filters."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import g20_run as prev
from g15_collect import ROOT, read, weights
from g17_collect import choose, verify
from g20_run import ROLES, digest, pin, write
from g21_build import BIN, MASS, SOURCE
from kg_fit import actor_files

OUT = Path("runs/g21")
OLD = prev.ACTORS["guide"]
SCALE = 0.30
BASE = "g21_soft"
TRAIN = list(range(111017000, 111017064))
FRESH = list(range(111018000, 111018064))
HOLD = list(range(111019000, 111019032))
TEST = list(range(111303000, 111303500)) + list(range(111901000, 111901500))
EXTRA = TEST[:64] + TEST[500:564]
ARMS = {
    "start": (BASE, BASE, TRAIN),
    "fresh": ("g21_first", "g21_first", FRESH),
    "winfresh": ("g21_w1", "g21_w1", FRESH),
    **{
        k: (BASE, v, HOLD)
        for k, v in {
            "base": BASE,
            "combat": "g21_combat",
            "build": "g21_build",
            "joint": "g21_joint",
        }.items()
    },
}


def lock_actor(label):
    loc = ROOT / label
    return {
        "policy": [digest(p) for p in weights(label)],
        "state": digest(loc / "joint.pt"),
        "graph": digest(loc / "relation.json"),
        "receipt": digest(loc / "summary.json"),
    }


def initial():
    import torch

    from g7_probe import network

    torch.set_num_threads(2)
    prior = prev.relation("guide")
    folder = ROOT / BASE
    folder.mkdir(exist_ok=True)
    spec = {"initial": lock_actor(OLD), "draft_scale": SCALE}
    pin(folder / "source.json", spec)
    if not (folder / "summary.json").exists():
        net = network(OLD)[0]
        with torch.no_grad():
            net.draft_out.weight.mul_(SCALE)
        state = torch.load(
            ROOT / OLD / "joint.pt", weights_only=True, map_location="cpu"
        )
        state["model"] = net.state_dict()
        torch.save(state, folder / "joint.pt")
        for i, f in enumerate(actor_files(folder)):
            net.export(f, i == 1, BASE, draft=i == 2)
        write(folder / "relation.json", prior)
    pin(
        folder / "summary.json",
        {
            **spec,
            "actors": [digest(p) for p in actor_files(folder)],
            "state": digest(folder / "joint.pt"),
            "config": digest(folder / "relation.json"),
        },
    )


def spec(k):
    a, b, seeds = ARMS[k]
    data = TRAIN + FRESH + HOLD + TEST
    if len(set(data)) != len(data) or set(data) & set(
        prev.TEST + prev.HOLD + prev.TRAIN + prev.FIRST
    ):
        raise ValueError("panel overlap")
    relation = prev.relation("guide")
    for name in {a, b}:
        if relation != json.loads((ROOT / name / "relation.json").read_text()):
            raise ValueError("graph changed")
        if name != BASE:
            from g21_fit import validate

            validate(name)
        else:
            folder = ROOT / BASE
            expected = {
                "initial": lock_actor(OLD),
                "draft_scale": SCALE,
                "actors": [digest(p) for p in actor_files(folder)],
                "state": digest(folder / "joint.pt"),
                "config": digest(folder / "relation.json"),
            }
            if json.loads((folder / "summary.json").read_text()) != expected:
                raise ValueError("stale initial policy")
    return {
        "starts": seeds,
        "before": lock_actor(a),
        "after": lock_actor(b),
        "bin": digest(BIN),
        "source": digest(SOURCE),
        "partition": digest(MASS),
        "selector": digest(Path("g17_collect.py")),
        "code": digest(Path(__file__)),
    }


def sample(task):
    k, h, s = task
    before, after, _ = ARMS[k]
    path = OUT / k / f"{h}-{s}.gz"
    if not path.exists():
        a, c, d = actor_files(ROOT / before)
        with TemporaryDirectory(dir=path.parent) as td:

            def run(name, idx):
                rows = Path(td) / name
                cmd = [BIN, a, c, h, str(s), "trace-cal", rows, "--draft", d]
                if before != after:
                    cmd += ["--after", *actor_files(ROOT / after)]
                raw = subprocess.check_output(
                    cmd,
                    env=dict(
                        os.environ,
                        SPIRE_ROOTS=json.dumps(idx),
                        SPIRE_RELATION=str(ROOT / before / "relation.json"),
                        VECLIB_MAXIMUM_THREADS="1",
                    ),
                )
                return raw, rows

            if k in ("build", "combat", "joint"):
                ref = OUT / "base" / path.name
                g = read(ref)[0]
                prefix = ref.with_suffix(".bin")
            else:
                raw, prefix = run("prefix", [])
                g = json.loads(raw)
            idx = choose(g, h, s)
            raw, rows = run("forks", idx)
            x, *lines = map(json.loads, raw.splitlines())
            if x != g or digest(prefix) != digest(rows):
                raise ValueError("changed prefix")
            verify(g, lines, idx)
            tmp = Path(td) / "rollout.gz"
            tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
            rows.replace(path.with_suffix(".bin"))
            Path(str(rows) + ".tail").replace(path.with_suffix(".tail"))
            tmp.replace(path)
    g, *lines = read(path)
    verify(g, lines, choose(g, h, s))
    print(k, h, s, len(lines), flush=True)
    return [digest(path.with_suffix(ext)) for ext in (".gz", ".bin", ".tail")]


def collect(k, n):
    folder = OUT / k
    folder.mkdir(exist_ok=True, parents=True)
    pin(folder / "plan.json", spec(k))
    jobs = [(k, h, s) for s in ARMS[k][2] for h in ROLES]
    with ThreadPoolExecutor(n) as pool:
        keys = list(pool.map(sample, jobs))
    pin(
        folder / "inputs.json",
        dict(zip([f"{h}-{s}" for _, h, s in jobs], keys, strict=True)),
    )


if __name__ == "__main__":
    for k in sys.argv[2:]:
        if k == "init":
            initial()
        else:
            collect(k, int(sys.argv[1]))
