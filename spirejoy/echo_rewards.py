"""Deterministic zipapp, offline payment table, and exact re-scoring against JoyRM 4."""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import rise_rewards
from canopy_rewards import checksum
from echo_observe import BINARY, ROOT
from junction_data import write
from rise_bundle import files as base_files
from rise_replay import CAPTURE, jobs
from v9_collect import digest, read

PACKAGE = ROOT / "JoyRM-5.pyz"
TABLE = ROOT / "payments.json"
ENTRY = b"""import argparse, gzip, json, sys
from importlib.resources import as_file, files
from joyrm.echo import EchoRewardModel

cli=argparse.ArgumentParser()
cli.add_argument("input",nargs="?",default="-")
cli.add_argument("--pretty",action="store_true")
args=cli.parse_args()
with as_file(files("joyrm").joinpath("model.json")) as model:
    judge=EchoRewardModel(model)
opener=gzip.open if args.input.endswith(".gz") else open
with (sys.stdin if args.input=="-" else opener(args.input,"rt",encoding="utf-8")) as stream:
    for line in stream:
        if line.strip():
            print(json.dumps(judge.evaluate(json.loads(line)),indent=2 if args.pretty else None,allow_nan=False))
"""


def files():
    return {
        **base_files(),
        "joyrm/echo.py": Path("joyrm/echo.py").read_bytes(),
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
        "prior": digest(rise_rewards.TABLE),
        "observer": digest(BINARY),
        "builder": digest(Path("echo_observe.py")),
        "scorer": digest(Path(__file__)),
        "data": checksum(
            {
                str(p.relative_to(ROOT)): digest(p)
                for p in (ROOT / "capture").glob("*/*.gz")
            }
        ),
    }


def inputs():
    old = rise_rewards.load()
    seen = Counter()
    binary = digest(BINARY)
    for name, src, n in jobs():
        split = "original" if name == "extra" else name
        stamp, *games = read(ROOT / "capture" / name / src.name)
        key = src.stem
        if stamp != [digest(src), binary, digest(CAPTURE / name / src.name), n] or len(
            games
        ) != (n or 1):
            raise ValueError("invalid observer archive")
        for g in games:
            i = seen[split, key]
            seen[split, key] += 1
            yield split, key, i, old[split][key][i], g
    if seen != {(s, k): len(a) for s, rows in old.items() for k, a in rows.items()}:
        raise ValueError("incomplete replay")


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
            r["version"] != "JoyRM/5"
            or not 0 <= r["reward"] <= 1
            or (r["reward"] > 0) != g["won"]
            or r.get("prior_reward", 0) != old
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
                    wins=1, increased=r["reward"] > old, decreased=r["reward"] < old
                )
                for mode in ("delayed_growth", "granted_return"):
                    matches = [m for m in r["matches"] if m["family"] == mode]
                    c[mode] += bool(matches)
                    c[mode + "_best"] += r["credited"] == mode
                    if matches:
                        priority = (r["reward"] - old, matches[0]["credit"])
                        if mode not in examples or priority > examples[mode][0]:
                            examples[mode] = (priority, g, r, key, i)
            print(sum(x["episodes"] for x in counts.values()), flush=True)
    if stamp != signature() or sum(x["episodes"] for x in counts.values()) != 2272:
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
