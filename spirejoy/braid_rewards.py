"""Build the self-contained judge and recompute only the scalar for every policy sample."""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import wake_rewards as prior
from braid_forks import ROOT
from canopy_rewards import checksum
from junction_data import write
from v9_collect import digest

PACKAGE = ROOT / "JoyRM-9.1.pyz"
TABLE = ROOT / "payments.json"


def files():
    entry = prior.ENTRY.replace(b"joyrm.wake", b"joyrm.braid").replace(
        b"WakeRewardModel", b"BraidRewardModel"
    )
    return {
        **prior.files(),
        "joyrm/braid.py": Path("joyrm/braid.py").read_bytes(),
        "__main__.py": entry,
    }


def verify(path=PACKAGE):
    data = files()
    with ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(data) or any(
            z.read(k) != v for k, v in data.items()
        ):
            raise ValueError("wrong reward model")


def build():
    ROOT.mkdir(exist_ok=True, parents=True)
    temp = PACKAGE.with_suffix(".tmp")
    with ZipFile(temp, "w") as z:
        for name, data in sorted(files().items()):
            z.writestr(ZipInfo(name), data)
    verify(temp)
    temp.replace(PACKAGE)


def signature():
    verify()
    return {
        "package": digest(PACKAGE),
        "parent": prior.signature(),
        "source": digest(Path(__file__)),
        "replay": digest(prior.TABLE),
    }


def load():
    d = json.loads(TABLE.read_text())
    if d["signature"] != signature() or checksum(d["payments"]) != d["sha256"]:
        raise ValueError("invalid scoring manifest")
    return d["payments"]


def isolated(games):
    with TemporaryDirectory() as tmp:
        buf = "".join(
            json.dumps(g, separators=(",", ":"), allow_nan=False) + "\n" for g in games
        )
        raw = subprocess.check_output(
            [sys.executable, "-I", "-S", PACKAGE.resolve()],
            cwd=tmp,
            input=buf,
            text=True,
            env={"PATH": os.defpath},
        )
        return [json.loads(line) for line in raw.splitlines()]


def score():
    old = prior.load()
    stamp = signature()
    records = defaultdict(lambda: defaultdict(list))
    stats = defaultdict(Counter)
    examples = {}
    stream = iter(prior.inputs())
    while batch := list(islice(stream, 48)):
        for (split, key, i, _, g), r in zip(
            batch, isolated([row[-1] for row in batch]), strict=True
        ):
            if not (
                r["version"] == "JoyRM/9.1"
                and 0 <= r["reward"] <= 1
                and (r["reward"] > 0) == g["won"]
                and r.get("wake_reward", 0) == old[split][key][i]
                and len(records[split][key]) == i
            ):
                raise ValueError("trajectory mismatch")
            records[split][key].append(r["reward"])
            c = stats[key.split("-")[0]]
            c["episodes"] += 1
            if not g["won"]:
                continue
            c.update(
                wins=1,
                growth_before=int(r["wake_scaling"] > 0),
                growth=int(r["scaling"] > 0),
                gap_before=int(r["wake_cost"] > 0),
                gap=int(r["gap_cost"] > 0),
            )
            for tag, priority in [
                ("growth", r["growth_bonus"]),
                ("rejected", r["wake_scaling"] if not r["scaling"] else 0),
                ("isolation", r["gap_cost"]),
                ("stranded", r["gap_cost"] if r["off_axis"] == 0.25 else 0),
                ("delayed", r["combat"] - r["direct_combat"]),
                ("return", r["return_bonus"]),
            ]:
                if priority > 0 and (
                    tag not in examples or priority > examples[tag][0]
                ):
                    examples[tag] = (priority, g, r, key, i)
        if sum(c["episodes"] for c in stats.values()) % 384 == 0:
            print(stats, flush=True)
    if sum(c["episodes"] for c in stats.values()) != 2464 or stamp != signature():
        raise ValueError("incomplete or stale data")
    for k, (_, g, r, key, i) in examples.items():
        print(k, key, i, flush=True)
        write(ROOT / (k + ".json"), g)
        write(ROOT / (k + "-receipt.json"), r)
    write(
        TABLE,
        {
            "signature": stamp,
            "sha256": checksum(records),
            "payments": records,
            "counts": stats,
        },
    )
    if load() != records:
        raise ValueError("serialized labels changed")
    print(stats)


if __name__ == "__main__":
    build()
    if sys.argv[1:] != ["--build"]:
        score()
