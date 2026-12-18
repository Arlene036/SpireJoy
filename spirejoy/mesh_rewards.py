"""Build JoyRM 11, score the same simulator data and measure changes to training targets."""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import numpy as np

import cohort_rewards as previous
from canopy_rewards import checksum
from cohort_signals import summarize
from joyrm.mesh import payment
from judge_catalog import TSV
from junction_data import write
from v9_collect import digest
from wake_rewards import inputs

ROOT = Path("runs/mesh")
PACKAGE = ROOT / "JoyRM-11.pyz"
TABLE = ROOT / "payments.json"
CASES = ("repeat", "idle", "save", "strength", "delay")
AXES = ("both", "pairs", "misses")


def eligible():
    if digest(TSV) != json.loads(Path("joyrm/model.json").read_text())["prior"]:
        raise ValueError("feature drift")
    for line in TSV.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        _, kind, key, text = line.split("\t")
        flags = {
            f.split("=")[0] for f in text.split(",") if f and float(f.split("=")[1])
        }
        if (
            kind == "card"
            and flags & {"TYPE_POWER", "TYPE_ATTACK", "TYPE_SKILL"}
            and not flags & {"MISSING", "KW_UNPLAYABLE", "RAR_BASIC", "RAR_SPECIAL"}
        ):
            yield key


def files():
    data = previous.files()
    meta = json.loads(data["joyrm/model.json"])
    meta["mesh_eligible"] = sorted(eligible())
    data["joyrm/model.json"] = json.dumps(meta, sort_keys=True).encode()
    data["joyrm/mesh.py"] = Path("joyrm/mesh.py").read_bytes()
    data["__main__.py"] = (
        data["__main__.py"]
        .replace(b"joyrm.cohort", b"joyrm.mesh")
        .replace(b"CohortRewardModel", b"MeshRewardModel")
    )
    return data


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
                r["version"] == "JoyRM/11"
                and r.get("cohort_reward", 0) == old
                and 0 <= y <= 1
                and (y > 0) == g["won"]
                and i == len(records[split][key])
            ):
                raise ValueError("label drift")
            records[split][key].append(y)
            c = counts[key.split("-")[0]]
            c["episodes"] += 1
            vals = [0.0] * 4
            if g["won"]:
                j, x, d = r["cohort_joy"], r["continuity"], r["friction"]
                vals = [y, old, payment(j, j, d)[1], payment(j, x, 0)[1]]
                seen = [a for f in r["channels"] for a in f["opening"]]
                used = sum(a["later"] for a in seen)
                recovered = sum(a["result"] in ("burn", "discard") for a in seen)
                c.update(
                    wins=1,
                    repeat=int(x > 0),
                    idle=int(d > 0),
                    both=int(d > 0 and r["off_axis"] > 0),
                    late=used,
                    rescued=recovered,
                    openings=len(seen),
                    unmatched=sum(a["result"] == "idle" for a in seen),
                    continuity=x,
                    friction=d,
                )
                for tag, v in zip(
                    CASES,
                    [x, d, used, r["growth_bonus"], r["combat"] - r["direct_combat"]],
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
        y = np.asarray(vals).reshape(-1, 4, 4)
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
