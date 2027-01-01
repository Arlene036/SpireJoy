"""Locate direct terminal feedback before parameter sharing transfers it to other menus."""

import json
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g118_train import teacher
from g120_train import STEPS
from g121_bank import rows
from g121_late import ARMS, credit, folder, shrink
from g121_train import OUT as TRAIN
from g121_train import pairs
from v8_collect import digest

OUT = Path("results/graph121-signal.json")


def report():
    tau = json.loads(TRAIN.read_text())["actors"]["joint"]["stats"]["1"]["tau"]
    logs = [
        json.loads(x)
        for x in (folder(ARMS["finals"]).parent / "train.jsonl")
        .read_text()
        .splitlines()
    ]
    if len(logs) != STEPS:
        raise ValueError("incomplete logs")
    late = list(rows("late"))
    doc = {"code": digest(Path(__file__)), "groups": {}}
    for idx, h in enumerate(HEROES):
        selected = [r for r in late if r["hero"] == h]
        t = {r["opening"]: r for r in selected}
        a = idx * 16
        draws = [l["openings"][a + 14 : a + 16] for l in logs]
        if not all(len(set(d)) == 2 and set(d) <= t.keys() for d in draws):
            raise ValueError("not an observed late state")
        affected = set()
        samples = []
        for s, r in t.items():
            zero, full = (credit(r["results"], v) for v in (False, True))
            p = r["prob"].astype(float)
            q0, q1 = (teacher(p, shrink(y), tau) for y in (zero, full))
            r0, r1 = map(pairs, (zero, full))
            qt = float(abs(q0 - q1).sum() / 2)
            rt = float(abs(r0 - r1).sum() / 2)
            if qt > 1e-12 or rt > 1e-12:
                affected.add(s)
            samples.append(
                {
                    "examples": sum(s in d for d in draws),
                    "q": qt,
                    "rank": rt,
                    "valid": int(r1.any()),
                    "win": int(np.any(full != zero)),
                }
            )
        doc["groups"][h] = {
            "n": len(t),
            "active": sum(m["valid"] for m in samples),
            "steps": len(logs),
            "slots": len(logs) * 2,
            "direct": sum(len(set(d) & affected) for d in draws),
            "steps_affected": sum(bool(affected & set(d)) for d in draws),
            "support": len(affected),
            "win_menus": [m for m in samples if m["win"]],
        }
    return doc


if __name__ == "__main__":
    d = report()
    OUT.write_text(encode(d) + "\n")
    print(d)
