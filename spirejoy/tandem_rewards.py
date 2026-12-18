"""Deterministic zipapp, offline payment table, and exact re-scoring against JoyRM 5."""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import echo_rewards
import tandem_data
from canopy_rewards import checksum
from echo_rewards import files as base_files
from junction_data import write
from tandem_collect import ROOT
from v9_collect import digest, read

PACKAGE = ROOT / "JoyRM-6.pyz"
TABLE = ROOT / "payments.json"
ENTRY = b"""import argparse, gzip, json, sys
from importlib.resources import as_file, files
from joyrm.tandem import TandemRewardModel

cli=argparse.ArgumentParser()
cli.add_argument("input",nargs="?",default="-")
cli.add_argument("--pretty",action="store_true")
args=cli.parse_args()
with as_file(files("joyrm").joinpath("model.json")) as model:
    judge=TandemRewardModel(model)
opener=gzip.open if args.input.endswith(".gz") else open
with (sys.stdin if args.input=="-" else opener(args.input,"rt",encoding="utf-8")) as stream:
    for line in stream:
        if line.strip():
            print(json.dumps(judge.evaluate(json.loads(line)),indent=2 if args.pretty else None,allow_nan=False))
"""


def files():
    return {
        **base_files(),
        "joyrm/tandem.py": Path("joyrm/tandem.py").read_bytes(),
        "echo_spend.py": Path("echo_spend.py").read_bytes().split(b"def report(")[0],
        "__main__.py": ENTRY,
    }


def verify(path=PACKAGE):
    data = files()
    with ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(data) or any(
            z.read(n) != v for n, v in data.items()
        ):
            raise ValueError("judge mismatch")


def build(path=PACKAGE):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp, "w") as z:
        for n, body in sorted(files().items()):
            info = ZipInfo(n)
            info.create_system = 3
            z.writestr(info, body)
    verify(tmp)
    tmp.replace(path)


def signature():
    verify()
    return {
        "package": digest(PACKAGE),
        "prior": digest(echo_rewards.TABLE),
        "observer": echo_rewards.signature(),
        "data": digest(tandem_data.INDEX),
        "scorer": digest(Path(__file__)),
    }


def inputs():
    old = echo_rewards.load()
    for split, key, i, _, g in echo_rewards.inputs():
        yield split, key, i, old[split][key][i], g
    for m in tandem_data.load():
        key = m["key"]
        games = read(tandem_data.CACHE / (key + "-train.gz"))
        for i, (g, win) in enumerate(zip(games, m["wins"], strict=True)):
            if win != int(g["won"]):
                raise ValueError("wrong density flags")
            yield "density", key, i, None, g


def batch_score(batch, folder):
    payload = "".join(
        json.dumps(g, separators=(",", ":"), allow_nan=False) + "\n" for *_, g in batch
    )
    scores = subprocess.check_output(
        [sys.executable, "-I", "-S", PACKAGE.resolve()],
        input=payload,
        text=True,
        cwd=folder,
        env={"PATH": os.defpath},
    )
    for item, line in zip(batch, scores.splitlines(), strict=True):
        split, key, i, old, g = item
        r = json.loads(line)
        if (
            r["version"] != "JoyRM/6"
            or not 0 <= r["reward"] <= 1
            or (r["reward"] > 0) != g["won"]
            or (old is not None and r.get("echo_reward", 0) != old)
        ):
            raise ValueError(f"receipt mismatch at {key} index {i}")
        yield split, key, i, old, g, r


def load():
    data = json.loads(TABLE.read_text())
    if data["signature"] != signature() or checksum(data["payments"]) != data["sha256"]:
        raise ValueError("invalid terminal payments")
    return data["payments"]


def score():
    stamp = signature()
    rows = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    examples = {}
    with TemporaryDirectory(dir=ROOT) as folder:
        iterator = iter(inputs())
        while batch := list(islice(iterator, 64)):
            for split, key, i, old, g, r in batch_score(batch, folder):
                if len(rows[split][key]) != i:
                    raise ValueError("misaligned policy labels")
                rows[split][key].append(r["reward"])
                c = counts[key.split("-")[0]]
                c["episodes"] += 1
                if not g["won"]:
                    continue
                c.update(
                    wins=1,
                    density_wins=int(split == "density"),
                    strength_before=r["echo_bonus"] > 0,
                    strength_now=r["growth_bonus"] > 0,
                    isolated=r["gap_cost"] > 0,
                    converted=r["conversion"] > 0,
                    rejected_returns=len(r["rejected_returns"]),
                    reduced_p=r["realized"] < r["echo_realized"],
                    raised=r["reward"] > r["echo_reward"],
                    lowered=r["reward"] < r["echo_reward"],
                )
                if any(
                    m["family"] == "granted_return" and m["credit"]
                    for m in r["matches"]
                ):
                    c["granted"] += 1
                for mode, priority in (
                    ("impact", r["conversion"]),
                    ("growth", r["growth_bonus"]),
                    ("isolation", r["gap_cost"]),
                    ("rejected", len(r["rejected_returns"])),
                ):
                    if priority and (
                        mode not in examples or priority > examples[mode][0]
                    ):
                        examples[mode] = (priority, g, r, key, i)
            print(sum(x["episodes"] for x in counts.values()), flush=True)
    if stamp != signature() or sum(x["episodes"] for x in counts.values()) != 2464:
        raise ValueError("inputs changed")
    for mode, (_, g, r, key, i) in examples.items():
        write(ROOT / (mode + ".json"), g)
        write(ROOT / (mode + "-receipt.json"), r)
        print(mode, key, i)
    write(
        TABLE,
        {
            "signature": stamp,
            "payments": rows,
            "sha256": checksum(rows),
            "counts": counts,
        },
    )
    if load() != rows:
        raise ValueError("payment mismatch")
    print(dict(counts))


if __name__ == "__main__":
    build()
    if sys.argv[1:] != ["--build"]:
        score()
