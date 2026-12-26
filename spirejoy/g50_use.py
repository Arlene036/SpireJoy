"""Replay the high explicit-gain arm to measure usage after reward selection."""

import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, STREAM, encode
from g29_usage import name, vocab
from g34_eval import measurements
from g35_eval import timing
from g36_events import audit
from g43_evidence import proof
from g43_report import receipts
from g49_bank import actor
from g50_bank import BASE
from g50_eval import lock, read
from g50_gain import counts
from g50_play import BIN, config, extra
from joyrm.scratch27 import evaluate
from joyrm.settled30 import trace, window
from v8_collect import digest


def delayed(g):
    first = {}
    for menu, n in zip(g["picks"], g["completed"], strict=True):
        kind, card = menu[2][menu[3]]
        if kind == 17:
            first.setdefault(name(vocab()[card][1]), n)
    evidence = {}
    ambiguous = Counter()
    for k, key in enumerate(sorted(g["bosses"], key=int)):
        fight = g["bosses"][key]
        ticks, _ = trace(fight, limit=window(fight, True))
        for _, origin, amount in ticks:
            if origin is None:
                ambiguous.update(ticks=1, damage=amount)
                continue
            event = fight["events"][origin][1][3]
            if event[0] != "play":
                raise ValueError("missing emitter")
            label = name(event[2])
            if label in first and first[label] <= k:
                evidence.setdefault(label, Counter()).update(ticks=1, damage=amount)
    for entry in evidence.values():
        entry["runs"] = 1
    return evidence, ambiguous


def run(row):
    h, s = row["hero"], row["opening"]
    cmd, env = actor(h, s, "cal", "-", BIN)
    env.update(extra(config("sequence50"), BASE), SPIRE_STREAM=str(STREAM))
    env["SPIRE_GAIN47"] = "4.0"
    g = json.loads(subprocess.check_output(cmd, env=env, timeout=180))
    r = {
        "hero": h,
        "opening": s,
        "stream": STREAM,
        "floor": g["floor"],
        "cap": int("cap" in g),
        "steps": g["end"],
        **evaluate(g),
    }
    v = measurements(h, r, g)
    v.update(timing(g))
    v.update(audit(g))
    v["flags"], v["cards43"] = proof(g, h, v)
    v["later"], v["ambiguous"] = delayed(g)
    return v


def main(n):
    data = json.loads(Path("results/graph50-gain.json").read_text())
    if data["actor"] != lock("sequence50"):
        raise ValueError("actor mismatch")
    by = read("sequence50")
    out = {"code": digest(Path(__file__)), "actor": data["actor"]}
    for h in HEROES:
        with ThreadPoolExecutor(n) as pool:
            rows = list(pool.map(run, by[h]))
        ref = data[h]["4"]
        if any(
            abs(sum(x[k] for x in rows) - v) > 1.0e-9 for k, v in ref["totals"].items()
        ):
            raise ValueError("rollout mismatch")

        if counts(rows, load_vocab()) != ref["picks"]:
            raise ValueError("selection mismatch")
        usage = {}
        late = {}
        shared = Counter()

        for r in rows:
            shared.update(r["ambiguous"])
            for k, values in r["later"].items():
                late.setdefault(k, Counter()).update(values)
            for k, flags in r["usage"].items():
                usage.setdefault(k, Counter()).update(flags)
        out[h] = {
            "delayed": late,
            "unassigned": shared,
            "usage": usage,
            "receipts": receipts(rows),
        }
        print(h, len(rows), flush=True)
    Path("results/graph50-use.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
