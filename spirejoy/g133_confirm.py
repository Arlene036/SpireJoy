"""Follow each held-out Act 2 choice with the new actor and four fresh streams."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g131_fork as bank
import g133_play as play
from g26_eval import encode
from g53_screen import execute
from g65_panel import paired
from g129_objective import distribution
from v8_collect import digest

ROOT = play.BASE / "confirm"
TRAIN = Path("results/graph133-training.json")
STREAM = "133200000"


def fresh(c, e):
    if e.get("SPIRE_STREAM") != "131020000" or c[5] != "sweep" or c[0] != play.BIN:
        raise ValueError("unexpected intervention")
    return execute(c, e | {"SPIRE_STREAM": STREAM})


def one(job):
    part, h, s, tag = job
    if part != "hold" or tag != "combat":
        raise ValueError("held combat only")
    p = ROOT / f"{h}-{s}.z"
    if not p.exists():
        v = bank.src.read(bank.src.entry(job[:3]))["menus"][tag]
        with patch.object(bank.src, "old", play), patch.object(bank, "execute", fresh):
            rows, caps = bank.simulate(job, v, "guard")
        bank.src.save(p, {"job": job, "rows": rows, "caps": caps})
    d = bank.src.read(p)
    if tuple(d["job"]) != job:
        raise ValueError("different menu")
    return d, digest(p)


def compare(r, x, scale):
    p = r["prob"] / sum(r["prob"])
    prior = r["values"][..., 3:6] @ np.array([0.3, 0.4, 0.3])
    stream = np.arange(4)
    joint = prior[(stream + r["opening"]) % 2, stream, :]
    target = distribution(joint, p, scale)[1]
    limited = np.clip(target, p / 3, p * 3)
    limited /= limited.sum()
    values = np.array(x["rows"])
    if values.shape != (4, len(p), 8) or not np.isfinite(values).all():
        raise ValueError("incomplete continuation results")
    q = values[..., 3:6].mean(0) @ np.array([0.3, 0.4, 0.3])
    rare = np.maximum(0, target - p) * (p < 0.001)
    result = {
        "fit": float((target - p) @ joint.mean(0)),
        "target": float((target - p) @ q),
        "limited": float((limited - p) @ q),
        "original_minus_limited": float((target - limited) @ q),
        "rare": float(rare @ (q - q @ p)),
        "rare_mass": float(rare.sum()),
        "raw_success": float((target - p) @ values[..., 0].mean(0)),
    }
    return result


def main(n):
    scale = json.loads(TRAIN.read_text())["groups"]
    inputs = {
        "actor": play.stamp("guard"),
        "stream": STREAM,
        "files": {
            str(f): digest(Path(f))
            for f in (
                "g133_confirm.py",
                "g131_fork.py",
                "g129_objective.py",
                "g65_panel.py",
                "joyrm/post127.py",
                bank.mark("hold"),
                TRAIN,
            )
        },
    }
    bank.src.guard(ROOT, inputs)
    rows = {
        (r["hero"], r["opening"]): r
        for r in bank.records("hold")
        if r["tag"] == "combat"
    }
    jobs = [("hold", h, s, "combat") for h, s in rows]
    out = {"inputs": inputs, "hashes": []}
    counts = defaultdict(Counter)
    metrics = defaultdict(list)
    with ProcessPoolExecutor(n) as pool:
        for job, (data, digest_) in zip(jobs, pool.map(one, jobs), strict=True):
            _, h, s, _ = job
            row = rows[h, s]
            out["hashes"].append(digest_)
            counts[h].update(
                menus=1,
                attempts=4 * len(row["prob"]),
                caps=data["caps"],
                discarded=int(data["caps"] > 0),
            )
            if not data["caps"]:
                metrics[h].append(compare(row, data, scale[h + "/combat"]["late"][1]))
            if len(out["hashes"]) % 24 == 0:
                print(len(out["hashes"]), len(jobs), flush=True)
    for h, group in metrics.items():
        agg = {k: paired([r[k] for r in group]) for k in group[0]}
        out[h] = {"counts": counts[h], "metrics": agg}
        print(h, counts[h], agg, flush=True)
    if play.stamp("guard") != inputs["actor"]:
        raise ValueError("guard changed")
    Path("results/graph133-confirm.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
