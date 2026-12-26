"""Exploratory within-Build swaps on 200 starts and one cross-hero check on 800."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode
from g28_eval import contrast
from g39_build import WORK, one
from g42_probe import fraction
from g43_swaps import FIELDS, OUT, PAIRS, POLICIES, check, lock, read
from joyrm.settled30 import evaluate
from v8_collect import digest

EXAMPLE = "routes43"
EXE = WORK / "target/release/examples" / EXAMPLE
GROUPS = ("map", "shop", "rest_smith", "remaining")


def build():
    src = (WORK / "examples/scratch39.rs").read_text()
    patch = """
        } else if d.dtype == dt::CARD_REWARD || {
            let group = match d.dtype {
                dt::MAP => "map",
                dt::SHOP => "shop",
                dt::REST | dt::SMITH => "rest_smith",
                _ => "remaining",
            };
            let swap = std::env::var("SPIRE_GROUP").unwrap();
            swap != group && swap != "all"
        } {
            self.draft"""
    out = one(
        src,
        "\n        } else if d.dtype == dt::CARD_REWARD {\n            self.draft",
        patch,
    )
    (WORK / f"examples/{EXAMPLE}.rs").write_text(out)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--offline",
            "--release",
            "--example",
            EXAMPLE,
            "-j",
            "3",
        ],
        cwd=WORK,
        check=True,
    )


def run(job):
    a, b, group, h, s = job
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        SPIRE_STREAM=str(STREAM),
        SPIRE_GROUP=group,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(POLICIES[a] / "edges.json"),
    )
    data = subprocess.check_output(
        [
            EXE,
            POLICIES[b] / "build.e2ew",
            POLICIES[a] / "combat.e2ew",
            h,
            str(s),
            "cal",
            "-",
            "--draft",
            POLICIES[a] / "build.e2ew",
        ],
        env=env,
        timeout=180,
    )
    g = json.loads(data)
    r = evaluate(g, full=True)
    return {
        "opening": s,
        "picks": g["picks"],
        "floor": g["floor"],
        "won": r["won"],
        "act1": int(r["acts"] >= 1),
        "act2": int(r["acts"] >= 2),
        "complete_j": r["joy"],
        "skip_fraction": fraction(g["picks"]),
        "cap": int("cap" in g),
    }


def inspect(label, n):
    a, b = PAIRS[label]
    meta = [lock(a), lock(b), digest(EXE), digest(Path(__file__))]
    if meta[0]["model"]["edges"] != meta[1]["model"]["edges"]:
        raise ValueError("different graph")
    data = read(a)
    result = {"meta": meta}
    with ThreadPoolExecutor(n) as pool:
        for phase in ("explore", "confirm"):
            section = result[phase] = {}
            groups = GROUPS if phase == "explore" else [result["selected"]]
            for h in HEROES:
                rows = [
                    x
                    for i, x in enumerate(data[h])
                    if (i % 5 == 1) == (phase == "explore")
                ]
                section[h] = {"n": len(rows)}
                for x in rows[:: len(rows) // 5]:
                    check(run((a, b, "none", h, x["opening"])), x)
                for group in groups:
                    cache = OUT / f"routes-{label}-{phase}-{h}-{group}.json"
                    if not cache.exists():
                        new = list(
                            pool.map(
                                run, [(a, b, group, h, r["opening"]) for r in rows]
                            )
                        )
                        info = {
                            "delta": contrast(new, rows, FIELDS),
                            "caps": sum(r["cap"] for r in new),
                        }
                        cache.write_text(encode([meta, info]))
                    source, info = json.loads(cache.read_text())
                    if source != meta:
                        raise ValueError("stale results")
                    section[h][group] = info
                    print(label, phase, h, group, info["delta"]["floor"], flush=True)
            if phase == "explore":
                result["selected"] = min(
                    GROUPS,
                    key=lambda k: sum(
                        section[h][k]["delta"]["floor"][0] for h in HEROES
                    ),
                )
    if [lock(a), lock(b)] != meta[:2]:
        raise ValueError("actor changed")
    Path(f"results/graph43-routes-{label}.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    build()
    for experiment in sys.argv[2:]:
        inspect(experiment, int(sys.argv[1]))
