"""Frozen post-menu policy swaps. Separate from component interventions and training."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from braid_forks import BINARY, PANEL, choose, validate
from joy14_eval import actors, check
from joyrm.wake import thin
from mesh_observe import strip
from pulse_reward import Pulse
from v9_collect import ROLES, digest, read

ROOT = Path("runs/joy15-review")
ARMS = ("binary", "build", "combat", "both")


def panel(jobs):
    control = actors("binary")
    trial = actors("joy14")
    # Both build readouts move together. All four arms start from the same parent.
    paths = {
        "binary": control,
        "build": [trial[0], control[1], trial[2]],
        "combat": [control[0], trial[1], control[2]],
        "both": trial,
    }
    signatures = {
        name: list(map(digest, [BINARY, *control, *suffix]))
        for name, suffix in paths.items()
    }

    source = check("dev", "binary")

    def run(key):
        role, seed = key.split("-")
        parent = strip(read(source / f"{key}.gz")[0])
        menu = choose(parent, key)
        matched = {}
        for name in ARMS:
            dest = ROOT / name / f"{key}.gz"
            expected = [key, signatures[name], menu]
            if jobs and not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                buf = subprocess.check_output(
                    [
                        BINARY,
                        *control[:2],
                        role,
                        seed,
                        "sweep",
                        "-",
                        str(menu[-1]),
                        "--draft",
                        control[2],
                        "--after",
                        *paths[name],
                    ]
                )
                rows = [json.loads(line) for line in buf.splitlines()]
                validate(rows, parent, menu, name)
                tmp = dest.with_suffix(".tmp")
                tmp.write_bytes(
                    gzip.compress(json.dumps(expected).encode() + b"\n" + buf, mtime=0)
                )
                tmp.replace(dest)
            stamp, *rows = read(dest)
            if stamp != expected:
                raise ValueError("suffix signature differs")
            matched[name] = validate(rows, parent, menu, name)
        print("matched", key, flush=True)
        return role, matched

    with ThreadPoolExecutor(jobs or 1) as pool:
        return list(pool.map(run, [f"{role}-{s}" for s in PANEL for role in ROLES]))


def contrasts(rows, metric):
    """Resample complete menus. Four siblings under one opening stay together."""
    if not rows:
        return {}
    totals = np.array(
        [[sum(x[metric] for x in row[arm]) for arm in ARMS] for row in rows]
    )
    binary, build, combat, both = totals.T
    idx = np.random.default_rng(1514).integers(0, len(rows), size=(5000, len(rows)))
    result = {}
    for tag, d in (
        ("build_effect", (build - binary + both - combat) / 2),
        ("combat_effect", (combat - binary + both - build) / 2),
        ("interaction", both - build - combat + binary),
    ):
        # Divide by four for each menu. Report percentage points.
        draws = 25 * d[idx].mean(1)
        result[tag] = [
            float(25 * d.mean()),
            *np.quantile(draws, [0.025, 0.975]).tolist(),
        ]
    return result


def aggregate(data):
    out = {}
    for role in ROLES:
        p = Pulse(role)

        def outcome(g, p=p):
            return (
                int(g["won"]),
                int(g["won"] and p.target(thin(g)) >= p.reference["cut"]),
            )

        rows = [
            {k: [outcome(g) for g in matched[k]] for k in ARMS}
            for h, matched in data
            if h == role
        ]
        out[role] = {"menus": len(rows), "continuations_per_arm": len(rows) * 4}
        for arm in ARMS:
            metrics = {}
            for i, measure in enumerate(["win", "highlight"]):
                changes = [
                    [a[i] - b[i] for a, b in zip(row[arm], row["binary"], strict=True)]
                    for row in rows
                ]
                metrics[measure] = {
                    "total": sum(x[i] for row in rows for x in row[arm]),
                    "gained": sum(v.count(1) for v in changes),
                    "lost": sum(v.count(-1) for v in changes),
                    "menus_up": sum(sum(v) > 0 for v in changes),
                    "menus_down": sum(sum(v) < 0 for v in changes),
                }
            out[role][arm] = metrics
        out[role]["contrast_pp"] = {
            name: contrasts(rows, i) for i, name in enumerate(("win", "highlight"))
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=0)
    data = aggregate(panel(parser.parse_args().jobs))
    text = json.dumps(data, indent=2)
    (ROOT / "swap.json").write_text(text + "\n")
    print(text)
