"""Build JoyRM 12, score the same simulator data and measure changes to training targets."""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import numpy as np

import mesh_rewards as previous
from canopy_rewards import checksum
from cohort_signals import summarize
from joyrm.cadence import payment
from junction_data import write
from v9_collect import digest
from wake_rewards import inputs

ROOT = Path("runs/cadence")
PACKAGE = ROOT / "JoyRM-12.pyz"
TABLE = ROOT / "payments.json"
CASES = ("quick", "relay", "strength", "delay", "idle")
AXES = ("vs_mesh", "no_flow", "no_redraw", "no_relay", "no_overlap")


def files():
    data = previous.files()
    data["joyrm/cadence.py"] = Path("joyrm/cadence.py").read_bytes()
    data["__main__.py"] = (
        data["__main__.py"]
        .replace(b"joyrm.mesh", b"joyrm.cadence")
        .replace(b"MeshRewardModel", b"CadenceRewardModel")
    )
    return data


def variants(r):
    if not r["reward"]:
        return [0.0] * (1 + len(AXES))
    b, x = r["cohort_joy"], r["continuity"]
    relay, redraw = [
        mean(f[k]["score"] for f in r["rhythm"]) for k in ("relay", "redraw")
    ]
    return [
        r["reward"],
        r["mesh_reward"],
        payment(b, x, 0)[1],
        payment(b, x, relay)[1],
        payment(b, x, redraw)[1],
        payment(b, 0, r["flow_score"])[1],
    ]


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = PACKAGE.with_suffix(".tmp")
    with ZipFile(tmp, "w") as z:
        for k, v in sorted(files().items()):
            z.writestr(ZipInfo(k), v)
    tmp.replace(PACKAGE)


def isolated(games):
    with TemporaryDirectory() as d:
        out = subprocess.check_output(
            [sys.executable, "-I", "-S", PACKAGE.resolve()],
            input="".join(
                json.dumps(g, separators=(",", ":"), allow_nan=False) + "\n"
                for g in games
            ),
            text=True,
            cwd=d,
            env={"PATH": os.defpath},
        )
    return [json.loads(s) for s in out.splitlines()]


def signature():
    data = files()
    with ZipFile(PACKAGE) as z:
        if sorted(data) != sorted(z.namelist()) or any(
            z.read(k) != v for k, v in data.items()
        ):
            raise ValueError("stale scorer")
    return {
        "model": digest(PACKAGE),
        "source": digest(Path(__file__)),
        "parent": previous.signature(),
        "table": digest(previous.TABLE),
    }


def load():
    d = json.loads(TABLE.read_text())
    if d["signature"] != signature() or checksum(d["payments"]) != d["sha256"]:
        raise ValueError("invalid payments")
    return d["payments"]


def score():
    parent = previous.load()
    stamp = signature()
    records = defaultdict(lambda: defaultdict(list))
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    stream = iter(inputs())
    examples = {}
    while batch := list(islice(stream, 48)):
        for (split, key, i, _, g), r in zip(
            batch, isolated([p[-1] for p in batch]), strict=True
        ):
            old = parent[split][key][i]
            y = r["reward"]
            if not (
                r["version"] == "JoyRM/12"
                and r.get("mesh_reward", 0) == old
                and 0 <= y <= 1
                and (y > 0) == g["won"]
                and i == len(records[split][key])
            ):
                raise ValueError("label drift")
            records[split][key].append(y)
            c = counts[key.split("-")[0]]
            c["episodes"] += 1
            vals = variants(r)
            if g["won"]:
                q, d = [
                    mean(f[k]["score"] for f in r["rhythm"])
                    for k in ("redraw", "relay")
                ]
                c.update(
                    wins=1,
                    flow=int(r["flow_score"] > 0),
                    quick=int(q > 0),
                    relay=int(d > 0),
                    both=int(min(q, d) > 0),
                    rapid=sum(len(f["rapid"]) for f in r["rhythm"]),
                    gain=y - old,
                )
                for tag, v in zip(
                    CASES,
                    [
                        q,
                        d,
                        r["growth_bonus"],
                        r["combat"] - r["direct_combat"],
                        r["friction"],
                    ],
                    strict=True,
                ):
                    if v > examples.get(tag, [0])[0]:
                        examples[tag] = (v, g, r)
            if split != "natural":
                groups[split, key].append(vals)
        if sum(c["episodes"] for c in counts.values()) % 480 == 0:
            print(counts, flush=True)
    tests = defaultdict(lambda: defaultdict(Counter))
    for (split, key), vals in groups.items():
        y = np.asarray(vals).reshape(-1, 4, len(AXES) + 1)
        for j, tag in enumerate(AXES, 1):
            tests[key.split("-")[0]][tag].update(
                summarize(y[:, :, 0], y[:, :, j], split in ("expanded", "density"))
            )
    if (
        len(groups) != 160
        or signature() != stamp
        or len(examples) != len(CASES)
        or {s: {k: len(v) for k, v in d.items()} for s, d in records.items()}
        != {s: {k: len(v) for k, v in d.items()} for s, d in parent.items()}
    ):
        raise ValueError("incomplete training sample")
    for tag, (_, g, r) in examples.items():
        write(ROOT / (tag + ".json"), g)
        write(ROOT / (tag + "-receipt.json"), r)
    print(counts, tests, flush=True)
    write(
        TABLE,
        {
            "signature": stamp,
            "sha256": checksum(records),
            "payments": records,
            "counts": counts,
            "signals": tests,
        },
    )
    if records != load():
        raise ValueError("serialization failure")


if __name__ == "__main__":
    build()
    score()
