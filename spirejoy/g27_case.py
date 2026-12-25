"""Replay the first divergent draft of the first graph-panel act clear, conditional on a fixed start."""

import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from effect_rules import load_vocab
from g26_eval import STREAM, encode
from g27_build import BUILD, TARGET
from g27_cross import crossed, read
from g27_rollout import collect
from joyrm.scratch27 import evaluate

REPS = 64


def build():
    path = TARGET.with_name("case27.rs")
    src = TARGET.read_text()
    anchor = '"sweep" => 0..1,'
    if src.count(anchor) != 1:
        raise ValueError("unmatched sweep")
    path.write_text(src.replace(anchor, f'"sweep" => 0..{REPS},'))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "case27",
            "--locked",
            "--release",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )
    return BUILD / "target/release/examples/case27"


def sample(binary, opening, on, index, n, expected):
    root = crossed("strong", on)
    env = dict(
        os.environ,
        SPIRE_RELATION=str(root / "edges.json"),
        SPIRE_STREAM=str(STREAM),
        VECLIB_MAXIMUM_THREADS="1",
    )
    with TemporaryDirectory() as tmp:
        command = [
            binary,
            root / "build.e2ew",
            root / "combat.e2ew",
            "Silent",
            str(opening),
            "sweep",
            str(Path(tmp) / "rows"),
            str(index),
        ]
        results = defaultdict(list)
        with subprocess.Popen(command, stdout=subprocess.PIPE, env=env) as p:
            natural = json.loads(next(p.stdout))
            if natural != expected:
                raise ValueError("natural replay changed")
            for line in p.stdout:
                g = json.loads(line)
                i, act, rep, choice, count = g["fork"]
                if (i, act, count) != (index, 1, n) or rep != len(results[choice]):
                    raise ValueError("unpaired branch")
                r = evaluate(g)
                results[choice].append(
                    {
                        "floor": g["floor"],
                        "joy": r["joy"],
                        "act1": int(r["acts"] > 0),
                        "won": r["won"],
                    }
                )
        if (
            p.returncode
            or set(results) != set(range(n))
            or any(len(x) != REPS for x in results.values())
        ):
            raise ValueError("incomplete sweeps")
    return results


def main():
    panel = read("strong", True)["Silent"]
    row = next(r for r in panel if r["act1"])
    opening = row["opening"]
    a, b = [
        collect(crossed("strong", on), "Silent", opening, STREAM)[1]
        for on in (False, True)
    ]
    j = next(
        j
        for j, (x, y) in enumerate(zip(a["picks"], b["picks"], strict=False))
        if x != y
    )
    m = a["picks"][j]
    _, floor, options, off, idx = m
    on = b["picks"][j][3]
    if (
        m[:3] != b["picks"][j][:3]
        or idx != b["picks"][j][-1]
        or a["kg"][j][1:2] != b["kg"][j][1:2]
        or a["kg"][j][3:5] != b["kg"][j][3:5]
        or off == on
    ):
        raise ValueError("not an identical public draft")
    vocab = load_vocab()
    names = [vocab[u][1] if k == 17 else "skip" for k, u in options]
    report = {
        "hero": "Silent",
        "opening": opening,
        "floor": floor,
        "options": names,
        "off": names[off],
        "on": names[on],
        "shift": b["kg"][j][2],
        "before": a["kg"][j][3],
        "natural_floors": [a["floor"], b["floor"]],
        "repetitions": REPS,
    }
    binary = build()
    for enabled, base in [(True, b), (False, a)]:
        runs = sample(binary, opening, enabled, idx, len(options), base)
        diff = [
            x["floor"] - y["floor"] for x, y in zip(runs[on], runs[off], strict=True)
        ]
        report["later_on" if enabled else "later_off"] = {
            "options": {
                names[i]: {
                    k: mean(x[k] for x in runs[i])
                    for k in ("floor", "joy", "act1", "won")
                }
                for i in range(len(options))
            },
            "deeper_tie_shallower": [
                sum(test(x) for x in diff)
                for test in (lambda x: x > 0, lambda x: x == 0, lambda x: x < 0)
            ],
        }
    Path("results/graph27-case.json").write_text(encode(report) + "\n")
    print(report)


if __name__ == "__main__":
    main()
