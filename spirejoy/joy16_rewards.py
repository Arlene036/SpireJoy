"""Build JoyRM 16, score the same simulator data and measure changes to training targets."""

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

import joy14_rewards as previous
from canopy_rewards import checksum
from cohort_signals import summarize
from joy16_replay import observer
from joy16_replay import traces as inputs
from joyrm.joy13 import STYLES
from joyrm.joy16 import payout
from junction_data import write
from v9_collect import digest

ROOT = Path("runs/joy16")
PACKAGE = ROOT / "JoyRM-16.pyz"
TABLE = ROOT / "payments.json"
CASES = STYLES
AXES = ("joy14", "corrected14", "no_synergy")
TERMS = ("output", "engine", "realization", "conversion", "reuse", "synergy")


def files():
    data = previous.files()
    for k in ("joyrm/lineage.py", "joyrm/joy16.py"):
        data[k] = Path(k).read_bytes()
    data["__main__.py"] = (
        data["__main__.py"]
        .replace(b"joyrm.joy14", b"joyrm.joy16")
        .replace(b"Joy14RewardModel", b"Joy16RewardModel")
    )
    return data


def variants(r):
    if not r["reward"]:
        return [0.0] * 4
    return [
        r["reward"],
        r["previous_reward"],
        r["corrected14"]["reward"],
        payout(r["rule16"], 0.0)["reward"],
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
        "observer": observer(),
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
                r["version"] == "JoyRM/16"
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
                q = r["rule16"]
                fs = r["mechanisms"]
                top = max(STYLES, key=q["styles"].get)
                c.update(
                    wins=1,
                    changed=int(abs(y - old) > 1e-8),
                    origin_changed=int(abs(vals[2] - old) > 1.0e-8),
                    corrected=vals[2],
                    joint=sum(f["joint_damage"] for f in fs),
                    relic=sum(f["relic_damage"] for f in fs),
                    recurring_fights=sum(bool(f["recurring"]) for f in fs),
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
                for f in fs:
                    c.update({"caller_" + k: v for k, v in f["provenance"].items()})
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
            print(sum(c["episodes"] for c in counts.values()), flush=True)
    tests = defaultdict(lambda: defaultdict(Counter))
    for (split, key), vals in groups.items():
        y = np.asarray(vals).reshape(-1, 4, len(AXES) + 1)
        tests[key.split("-")[0]]["attribution"].update(
            summarize(y[:, :, 2], y[:, :, 1], split in ("expanded", "density"))
        )
        for j, tag in enumerate(AXES, 1):
            tests[key.split("-")[0]][tag].update(
                summarize(y[:, :, 0], y[:, :, j], split in ("expanded", "density"))
            )
    if (
        len(groups) != 160
        or signature() != stamp
        or len(examples) != len(CASES)
        or sum(c["wins"] for c in counts.values()) != 1431
        or {s: {k: len(v) for k, v in d.items()} for s, d in records.items()}
        != {s: {k: len(v) for k, v in d.items()} for s, d in parent.items()}
    ):
        raise ValueError("incomplete training sample")
    for tag, (_, g, r) in examples.items():
        write(ROOT / (tag + ".json"), g)
        write(ROOT / (tag + "-receipt.json"), r)
    print(
        "verified reward labels",
        sum(c["episodes"] for c in counts.values()),
        flush=True,
    )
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
