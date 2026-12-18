"""Build JoyRM 14, score the same simulator data and measure changes to training targets."""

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

import joy13_rewards as previous
from canopy_rewards import checksum
from cohort_signals import summarize
from joy13_rewards import inputs
from joyrm.joy13 import STYLES, payment
from junction_data import write
from v9_collect import digest

ROOT = Path("runs/joy14")
PACKAGE = ROOT / "JoyRM-14.pyz"
TABLE = ROOT / "payments.json"
CASES = STYLES
AXES = (
    "joy13",
    "no_output",
    "no_engine",
    "no_realization",
    "no_conversion",
    "no_reuse",
    "no_style",
)
TERMS = ("output", "engine", "realization", "conversion", "reuse")


def files():
    data = previous.files()
    data["joyrm/joy14.py"] = Path("joyrm/joy14.py").read_bytes()
    data["__main__.py"] = (
        data["__main__.py"]
        .replace(b"joyrm.joy13", b"joyrm.joy14")
        .replace(b"Joy13RewardModel", b"Joy14RewardModel")
    )
    return data


def variants(r):
    if not r["reward"]:
        return [0.0] * (1 + len(AXES))
    q = r["rule14"]
    vals = [q[k] for k in TERMS]
    result = [
        payment(*[0.0 if j == i else v for j, v in enumerate(vals)], q["styles"])[
            "reward"
        ]
        for i in range(len(vals))
    ]
    return [
        r["reward"],
        r["previous_reward"],
        *result,
        payment(*vals, dict.fromkeys(STYLES, 0.0))["reward"],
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
                r["version"] == "JoyRM/14"
                and r.get("previous_reward", 0) == old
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
                q = r["rule14"]
                fs = r["mechanisms"]
                top = max(STYLES, key=q["styles"].get)
                c.update(
                    wins=1,
                    support_only=sum(
                        f["flow"]["paid"] > 0 and not f["sly"]["linked"] for f in fs
                    ),
                    recovered=sum(
                        f["flow"]["paid"] > 0
                        and not f["sly"]["linked"]
                        and f["styles"]["sly_cycle"] > 0
                        for f in fs
                    ),
                    flow_paid=sum(f["flow"]["paid"] for f in fs),
                    assisted=sum(f["flow"]["assisted"] > 0 for f in fs),
                    passive=sum(f["flow"]["passive_hits"] for f in fs),
                    previous_sly=r["rule13"]["styles"]["sly_cycle"],
                    assigned=sum(sum(f["mass"].values()) * f["damage"] for f in fs),
                    **{"sum_" + k: x for k, x in q["styles"].items()},
                    cap=int(q["joy"] == 1),
                    previous=old,
                    new=y,
                    measured=sum(b["attributed"] for b in fs),
                    damage=sum(b["damage"] for b in fs),
                    strength_support=sum(bool(b["supported_hits"]) for b in fs),
                    strength_delta=sum(bool(b["strength_uplift"]) for b in fs),
                    auto=sum(b["sly"]["paid"] for b in fs),
                    native=sum(b["sly"]["native"] for b in fs),
                    acquired=sum(b["sly"]["acquired"] for b in fs),
                    **{k: q[k] for k in (*TERMS, "general", "bonus", "P")},
                )
                c["top_" + top if q["bonus"] else "no_bonus"] += 1
                for k, val in zip(AXES, vals[1:], strict=True):
                    c["lift_" + k] += y - val
                for tag, v in q["styles"].items():
                    c["positive_" + tag] += int(v > 0)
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
