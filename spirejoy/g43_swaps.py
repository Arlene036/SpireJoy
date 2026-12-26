"""Post-training only. Swap a single exported module or the graph dose on matched openings."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import HEROES, STREAM, encode
from g28_eval import contrast
from g39_build import BIN
from g41_graph import changed
from g41_swap import FIELDS
from g42_probe import fraction
from g43_design import OUT, POLICIES
from g43_eval import lock, read
from joyrm.settled30 import evaluate
from v8_collect import digest

PAIRS = {"strict": ("strict43", "rank43"), "practice": ("practice43", "combine43")}


def run(job):
    draft, build, combat, h, s, edge = job
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(edge),
    )
    args = [
        BIN,
        POLICIES[build] / "build.e2ew",
        POLICIES[combat] / "combat.e2ew",
        h,
        str(s),
        "cal",
        "-",
        "--draft",
        POLICIES[draft] / "build.e2ew",
    ]
    g = json.loads(subprocess.check_output(args, env=env, timeout=180))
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


def check(y, x):
    if y["picks"] != x["picks"] or any(
        abs(y[f] - x[f]) > 1e-7 for f in (*FIELDS, "cap")
    ):
        raise ValueError("unmatched self swap")


def inspect(a, b, pool):
    meta = [
        lock(a),
        lock(b),
        digest(Path(__file__)),
        digest(Path("g42_probe.py")),
        digest(Path("g41_graph.py")),
    ]
    if meta[0]["model"]["edges"] != meta[1]["model"]["edges"]:
        raise ValueError("graph drift")
    data = {k: read(k) for k in (a, b)}
    report = {"meta": meta}
    with TemporaryDirectory() as tmp:
        factors = {1: POLICIES[a] / "edges.json"}
        coef = json.loads(factors[1].read_text())["coefficients"]
        for k in (0, 4):
            factors[k] = Path(tmp) / f"{k}.json"
            factors[k].write_text(encode({"coefficients": [k * x for x in coef]}))
        for h in HEROES:
            rows = {k: data[k][h][1::5] for k in (a, b)}
            for k in (a, b):
                for x in rows[k][::40]:
                    check(run((k, k, k, h, x["opening"], factors[1])), x)
            section = report[h] = {
                "n": len(rows[a]),
                "both": contrast(rows[b], rows[a], FIELDS),
            }
            for name, d, u, c, scale, base in (
                ("draft", b, a, a, 1, a),
                ("other_build", a, b, a, 1, a),
                ("combat", a, a, b, 1, a),
                ("restore_draft", a, b, b, 1, b),
                ("restore_combat", b, b, a, 1, b),
                ("off", b, b, b, 0, b),
                ("four", b, b, b, 4, b),
            ):
                path = OUT / f"swap-{a}-{h}-{name}.json"
                if not path.exists():
                    jobs = [
                        (d, u, c, h, v["opening"], factors[scale]) for v in rows[base]
                    ]
                    results = list(pool.map(run, jobs))
                    info = {
                        "delta": contrast(results, rows[base], FIELDS),
                        "caps": sum(x["cap"] for x in results),
                    }
                    if name in ("draft", "restore_draft", "off", "four"):
                        info["changed"] = sum(
                            changed(x["picks"], y["picks"])
                            for x, y in zip(results, rows[base], strict=True)
                        )
                    path.write_text(encode([meta, info]))
                source, r = json.loads(path.read_text())
                if source != meta:
                    raise ValueError("wrong experiment")
                section[name] = r
                print(h, name, round(r["delta"]["floor"][0], 3), flush=True)
    if meta[:2] != [lock(a), lock(b)]:
        raise ValueError("inputs changed")
    return report


if __name__ == "__main__":
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        for key in sys.argv[2:] or PAIRS:
            Path(f"results/graph43-swap-{key}.json").write_text(
                encode(inspect(*PAIRS[key], pool)) + "\n"
            )
