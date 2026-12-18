"""Run the standalone reward distribution as an offline job before PPO.

The child receives only a terminal deck, encounter events and the victory flag.
It cannot inspect a policy, the alternatives in a menu, or a player's choices.
"""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import canopy_data
import recur_score
from canopy_collect import OUT, ROOT
from joyrm.bundle import verify
from junction_data import write
from relay_cache import paths
from v9_collect import digest, read

DISTRIBUTION = ROOT / "JoyRM-3.pyz"
TABLE = ROOT / "payments.json"


def signature():
    return {
        "reward_job": digest(Path(__file__)),
        "package": digest(DISTRIBUTION),
        "natural_and_legacy": digest(recur_score.OUTPUT),
        "expanded": digest(canopy_data.FIT),
    }


def inputs():
    old = recur_score.scores()
    for k, (stamp, expected) in old["natural"].items():
        role, start = k.split("-")
        f = paths("binary", role, int(start))[0][0]
        if digest(f) != stamp:
            raise ValueError("wrong natural episode")
        (g,) = read(f)
        yield "natural", k, g, expected
    seen = Counter()
    for k, group in recur_score.training_groups():
        compare = old["forks"][k][seen[k]]
        seen[k] += 1
        for game, expected in zip(group, compare, strict=True):
            yield "original", k, game, expected
    for m in canopy_data.load():
        k = m["key"]
        f = OUT / (k + ".gz")
        if digest(f) != m["games"]:
            raise ValueError("changed branch episodes")
        _, *games = read(f)
        for i, (w, expected) in enumerate(m["payoffs"]):
            g = games[i]
            if w != g["won"] or g["fork"] != [m["idx"], m["act"], i // 4, i % 4, 4]:
                raise ValueError("incorrect training stream")
            yield "expanded", k, g, expected


def infer(folder, batch):
    payload = "".join(
        json.dumps(
            {k: g[k] for k in ("deck", "won", "bosses")},
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
        for _, _, g, _ in batch
    )
    out = subprocess.run(
        [sys.executable, "-I", "-S", str(DISTRIBUTION.resolve())],
        cwd=folder,
        env={"PATH": os.defpath},
        input=payload,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    for (group, k, g, expected), line in zip(
        batch, out.stdout.splitlines(), strict=True
    ):
        row = json.loads(line)
        if (
            row["version"] != "JoyRM/3"
            or row["reward"] != expected
            or (row["reward"] > 0) != g["won"]
            or not 0 <= row["reward"] <= 1
        ):
            raise ValueError("out-of-process score mismatch")
        yield group, k, row


def load():
    artifact = json.loads(TABLE.read_text())
    if artifact["signature"] != signature() or artifact["sha256"] != checksum(
        artifact["payments"]
    ):
        raise ValueError("changed payout artifact")
    return artifact["payments"]


def checksum(table):
    return sha256(
        json.dumps(table, allow_nan=False, sort_keys=True).encode()
    ).hexdigest()


def main():
    stamp = signature()
    counts = defaultdict(Counter)
    table = defaultdict(lambda: defaultdict(list))

    def process(folder, batch):
        for split, k, row in infer(folder, batch):
            table[split][k].append(row["reward"])
            c = counts[split]
            c["games"] += 1
            if row["reward"] > 0:
                c["wins"] += 1
                c["eligible"] += row["build"] > 0
                c["realized"] += row["realized"] > 0
                c["J_high"] += row["joy"] >= 0.70

    with TemporaryDirectory(dir=ROOT) as folder:
        verify(DISTRIBUTION)
        batch = []
        for entry in inputs():
            batch.append(entry)
            if len(batch) == 96:
                process(folder, batch)
                batch.clear()
                print(sum(c["games"] for c in counts.values()), flush=True)
        if batch:
            process(folder, batch)
    if stamp != signature() or {k: v["games"] for k, v in counts.items()} != {
        "natural": 256,
        "original": 1152,
        "expanded": 864,
    }:
        raise ValueError("incomplete offline job")
    write(
        TABLE,
        {
            "payments": table,
            "signature": stamp,
            "sha256": checksum(table),
            "counts": counts,
        },
    )
    if load() != table:
        raise ValueError("payment mismatch")
    print("scored", counts, flush=True)


if __name__ == "__main__":
    main()
