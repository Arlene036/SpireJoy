"""Diagnostic only. Intervene on how much of the proposed turn gets executed."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g28_eval import contrast
from g39_build import WORK, one
from g49_bank import actor
from g50_bank import CFG, digest_bytes, path, tasks
from g50_search import patch
from joyrm.settled30 import evaluate
from v8_collect import digest

BIN = WORK / "target/release/examples/handoff50"
MODES = ("parent", "one", "two", "full")
METRICS = ("floor", "clear", "act1", "act2", "won", "joy")


def build():
    target = WORK / "examples/handoff50.rs"
    src = patch(target.with_name("scratch39.rs").read_text())
    src = one(
        src,
        "let mut plan50=",
        """let mut turn_id50=None;
    let keep50=std::env::var("SPIRE_KEEP50").unwrap().parse::<usize>().unwrap();
    let mut plan50=""",
    )
    src = one(
        src,
        "if plan50.is_empty(){",
        """let state50=d.combat.as_ref().unwrap();
    let key50=Some((state50.fight,state50.turn));
    if key50!=turn_id50{
        assert!(plan50.is_empty());
        turn_id50=key50;""",
    )
    src = one(
        src, "plan50.extend(moves);", "plan50.extend(moves.into_iter().take(keep50));"
    )
    src = one(src, "plan50.pop_front().unwrap()", "plan50.pop_front().unwrap_or(c)")
    target.write_text(src)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "handoff50",
            "--offline",
            "--locked",
            "-j",
            "3",
        ],
        cwd=WORK,
        check=True,
    )


def trace(t):
    _, hero, seed = t
    cmd, env = actor(hero, seed, "cal", "-", BIN)
    original = json.loads(path(t).read_text())
    output = {}
    for name, keep in zip(MODES, (0, 1, 2, 32), strict=True):
        env.update(SPIRE_KEEP50=str(keep), SPIRE_PROPOSE50=CFG if keep else "0,0,0")
        g = json.loads(subprocess.check_output(cmd, env=env, timeout=180))
        if "cap" in g or (keep == 32 and digest_bytes(g) != original["log"]):
            raise ValueError(("unmatched or truncated", name, hero, seed))
        if (
            keep
            and original["plans"]
            and g["probes50"][0][3:] != original["plans"][0][3:]
        ):
            raise ValueError("first plan mismatch")
        v = evaluate(g, full=True)
        output[name] = {
            "opening": seed,
            "floor": g["floor"],
            "clear": v["cleared"],
            "act1": int(v["acts"] >= 1),
            "act2": int(v["acts"] >= 2),
            "won": int(g["won"]),
            "joy": v["joy"],
        }
    return hero, output


def run(workers):
    data = {"source": digest(Path(__file__)), "bin": digest(BIN), "config": CFG}
    with ThreadPoolExecutor(workers) as pool:
        runs = list(pool.map(trace, tasks("panel")))
    for h in HEROES:
        rows = {k: [r[k] for hero, r in runs if h == hero] for k in MODES}
        data[h] = {
            "n": len(rows["full"]),
            "totals": {
                k: {m: sum(r[m] for r in rs) for m in METRICS} for k, rs in rows.items()
            },
            "paired": {
                a + "-" + b: contrast(rows[a], rows[b], METRICS)
                for a, b in (
                    ("one", "parent"),
                    ("two", "one"),
                    ("full", "one"),
                    ("full", "parent"),
                )
            },
        }
        print(h, data[h]["totals"], flush=True)
    Path("results/graph50-handoff.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(int(sys.argv[1]))
