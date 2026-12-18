"""Package and run the terminal model without access to policy code or weights."""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import braid_rewards
import wake_rewards
from canopy_rewards import checksum
from junction_data import write
from v9_collect import digest

ROOT = Path("runs/cohort")
PACKAGE = ROOT / "JoyRM-10.pyz"
TABLE = ROOT / "payments.json"


def files():
    data = braid_rewards.files()
    data["__main__.py"] = wake_rewards.ENTRY.replace(
        b"joyrm.wake", b"joyrm.cohort"
    ).replace(b"WakeRewardModel", b"CohortRewardModel")
    data["joyrm/cohort.py"] = Path("joyrm/cohort.py").read_bytes()
    return data


def verify(path=PACKAGE):
    data = files()
    with ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(data) or any(
            z.read(k) != v for k, v in data.items()
        ):
            raise ValueError("invalid model files")


def build():
    ROOT.mkdir(exist_ok=True, parents=True)
    temp = PACKAGE.with_suffix(".tmp")
    with ZipFile(temp, "w") as z:
        for k, v in sorted(files().items()):
            z.writestr(ZipInfo(k), v)
    verify(temp)
    temp.replace(PACKAGE)


def isolated(games):
    buf = "".join(
        json.dumps(g, separators=(",", ":"), allow_nan=False) + "\n" for g in games
    )
    with TemporaryDirectory() as tmp:
        raw = subprocess.check_output(
            [sys.executable, "-I", "-S", PACKAGE.resolve()],
            cwd=tmp,
            env={"PATH": os.defpath},
            input=buf,
            text=True,
        )
    return [json.loads(s) for s in raw.splitlines()]


def signature():
    verify()
    return {
        "package": digest(PACKAGE),
        "parent": braid_rewards.signature(),
        "source": digest(Path(__file__)),
        "reference": digest(braid_rewards.TABLE),
    }


def load():
    d = json.loads(TABLE.read_text())
    if d["signature"] != signature() or checksum(d["payments"]) != d["sha256"]:
        raise ValueError("inconsistent labels")
    return d["payments"]


def score():
    old = braid_rewards.load()
    stamp = signature()
    records = defaultdict(lambda: defaultdict(list))
    stats = defaultdict(Counter)
    stream = iter(wake_rewards.inputs())
    examples = {}
    while batch := list(islice(stream, 48)):
        for (split, key, i, _, g), r in zip(
            batch, isolated([t[-1] for t in batch]), strict=True
        ):
            amount = r["reward"]
            prev = old[split][key][i]
            if not (
                r["version"] == "JoyRM/10"
                and 0 <= prev <= amount <= 1
                and (amount > 0) == g["won"]
                and len(records[split][key]) == i
            ):
                raise ValueError("trajectory mismatch")
            records[split][key].append(amount)
            c = stats[key.split("-")[0]]
            c["episodes"] += 1
            if not g["won"]:
                continue
            weak = 0 < r["observed_gap"] < 1
            if (amount > prev) != (weak and r["realized"] > 0):
                raise ValueError("changed payment outside ablation")
            c.update(
                wins=1,
                waived=int(amount > prev),
                gap=int(r["gap_cost"] > 0),
                growth=int(r["growth_bonus"] > 0),
            )
            for tag, val in [
                ("growth", r["growth_bonus"]),
                ("isolation", r["gap_cost"]),
                ("waived", amount - prev),
                ("delayed", r["combat"] - r["direct_combat"]),
                ("return", r["return_bonus"]),
            ]:
                if val > examples.get(tag, [0])[0]:
                    examples[tag] = val, g, r
        if sum(c["episodes"] for c in stats.values()) % 384 == 0:
            print(stats, flush=True)
    if (
        sum(c["episodes"] for c in stats.values()) != 2464
        or signature() != stamp
        or {s: {k: len(v) for k, v in d.items()} for s, d in records.items()}
        != {s: {k: len(v) for k, v in d.items()} for s, d in old.items()}
    ):
        raise ValueError("incomplete payments")
    for tag, (_, g, r) in examples.items():
        write(ROOT / (tag + ".json"), g)
        write(ROOT / (tag + "-receipt.json"), r)
    write(
        TABLE,
        {
            "signature": stamp,
            "payments": records,
            "sha256": checksum(records),
            "counts": stats,
        },
    )
    if load() != records:
        raise ValueError("serialization mismatch")
    print(stats)


if __name__ == "__main__":
    build()
    score()
