"""Score complete simulated episodes with the isolated JoyRM 4 executable."""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import canopy_rewards
from junction_data import write
from rise_bundle import PACKAGE, verify
from rise_capture import BINARY, ROOT
from rise_replay import CAPTURE, jobs
from v9_collect import digest, read

TABLE = ROOT / "payments.json"


def signature():
    return {
        "model": digest(PACKAGE),
        "job": digest(Path(__file__)),
        "observer": digest(BINARY),
        "training": canopy_rewards.signature(),
        "capture": digest(Path("rise_capture.py")),
        "replay": digest(Path("rise_replay.py")),
        "traces": canopy_rewards.checksum(
            {str(p.relative_to(CAPTURE)): digest(p) for p in CAPTURE.glob("*/*.gz")}
        ),
    }


def inputs():
    buffers = defaultdict(list)
    for split, src, n in jobs():
        stamp, *rows = read(CAPTURE / split / src.name)
        if stamp != [digest(src), digest(BINARY), n] or len(rows) != (n or 1):
            raise ValueError("changed replay manifest")
        buffers["original" if split == "extra" else split, src.stem].extend(rows)
    counts = Counter()
    for split, key, game, old in canopy_rewards.inputs():
        i = counts[split, key]
        attach = buffers[split, key][i]
        counts[split, key] += 1
        bosses = game["bosses"]
        if bosses.keys() != attach.keys():
            raise ValueError("wrong replay bosses")
        g = {
            "won": game["won"],
            "deck": game["deck"],
            "bosses": {k: {**v, **attach[k]} for k, v in bosses.items()},
        }
        yield split, key, i, g, old
    if counts != {k: len(a) for k, a in buffers.items()}:
        raise ValueError("unmatched points")


def score(folder, batch):
    payload = "".join(
        json.dumps(g, allow_nan=False, separators=(",", ":")) + "\n"
        for _, _, _, g, _ in batch
    )
    data = subprocess.check_output(
        [sys.executable, "-I", "-S", str(PACKAGE.resolve())],
        cwd=folder,
        env={"PATH": os.defpath},
        input=payload,
        text=True,
    )
    for (split, key, i, g, old), line in zip(batch, data.splitlines(), strict=True):
        r = json.loads(line)
        if (
            r["version"] != "JoyRM/4"
            or not 0 <= r["reward"] <= 1
            or (r["reward"] > 0) != g["won"]
            or g["won"]
            and 0.1 + 0.9 * r["previous_joy"] != old
        ):
            raise ValueError("wrong payment")
        yield split, key, i, g, old, r


def load():
    obj = json.loads(TABLE.read_text())
    if obj["signature"] != signature() or obj["sha256"] != canopy_rewards.checksum(
        obj["payments"]
    ):
        raise ValueError("unverified payments")
    return obj["payments"]


def main():
    verify(PACKAGE)
    stamp = signature()
    counts = defaultdict(Counter)
    rows = defaultdict(lambda: defaultdict(list))
    examples = {}

    def run(folder, batch):
        for split, key, i, g, old, r in score(folder, batch):
            a = rows[split][key]
            if len(a) != i:
                raise ValueError("changed action order")
            a.append(r["reward"])
            role = key.split("-")[0]
            c = counts[role]
            c["episodes"] += 1
            if not g["won"]:
                continue
            c.update(
                wins=1,
                growth=r["growth_bonus"] > 0,
                miss=r["gap_cost"] > 0,
                net_positive=sum(x["net"] > 0 for x in r["growth"]),
                stale=r["previous_joy"] > (r["realized"] + r["combat"]) / 2,
                changed=old != r["reward"],
            )
            for metric in ("growth_bonus", "gap_cost"):
                if r[metric] > examples.get(metric, (0,))[0]:
                    examples[metric] = (r[metric], g, r, key, i)

    with TemporaryDirectory(dir=ROOT) as folder:
        batch = []
        for item in inputs():
            batch.append(item)
            if len(batch) == 64:
                run(folder, batch)
                batch.clear()
                print(sum(v["episodes"] for v in counts.values()), flush=True)
        if batch:
            run(folder, batch)
    if stamp != signature() or {
        k: sum(map(len, a.values())) for k, a in rows.items()
    } != {"natural": 256, "expanded": 864, "original": 1152}:
        raise ValueError("incomplete training data")
    for metric, (_, game, receipt, key, i) in examples.items():
        (ROOT / (metric + ".json")).write_text(
            json.dumps(game, separators=(",", ":")) + "\n"
        )
        write(ROOT / (metric + "-receipt.json"), receipt)
        print(metric, key, i)
    write(
        TABLE,
        {
            "signature": stamp,
            "counts": counts,
            "payments": rows,
            "sha256": canopy_rewards.checksum(rows),
        },
    )
    if load() != rows:
        raise ValueError("payment mismatch")
    print(counts)


if __name__ == "__main__":
    main()
