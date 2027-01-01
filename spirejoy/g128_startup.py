"""Post-test case study only. Intervene once at each first legal opportunity."""

import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import g128_data as data
import g128_play as play
from g26_eval import encode
from g29_usage import name, vocab
from g55_bank import offset
from g56_policy import offset as penalty
from joyrm.settled30 import credit, scalar, trace, window
from v8_collect import digest
from v9_data import decode

CARD = "MASTER_PLANNER"
REPEATS = 6


def softmax(z):
    z = np.exp(z - max(z))
    return z / z.sum()


def observe(b):
    events = b["events"]
    t = window(b, True)
    plays = {i for i, (_, _, _, e) in events if e[0] == "play" and e[2] == CARD}
    edges = trace(b, limit=t)[1] if plays else []
    active = [i for i, (_, _, _, e) in events if e[:2] == ["flash", "MasterPlanner"]]
    count = (
        sum(e[0] == "discard" and i > min(plays) for i, (_, _, _, e) in events)
        if plays
        else 0
    )
    marks = {
        uid
        for i in active
        if i + 1 < len(events)
        for uid in set(b["observed"][i + 1][1]) - set(b["observed"][i][1])
    }
    return {
        "cleared": int(b["cleared"]),
        "battle_score": scalar(credit(b, limit=t)[0]),
        "installed": int(bool(plays)),
        "marks": len(marks),
        "later_discard": count,
        "marked_auto": sum(src in plays and tag == "marked" for src, _, tag in edges),
    }


def one(r):
    seed = r["opening"]
    ids = vocab()
    j = next(
        i
        for _, _, opts, a, i in r["picks"]
        if opts[a][0] == 17 and name(ids[opts[a][1]][1]) == CARD
    )
    settings = SimpleNamespace(settings=play.settings)
    with TemporaryDirectory() as tmp, patch.object(data, "old", settings):
        path = Path(tmp) / "cal"
        g = data.trace("Silent", seed, path)
        src = play.path("joint", "Silent", seed)
        if digest(src) != r["event_hash"]:
            raise ValueError("changed original")
        observed = json.loads(zlib.decompress(src.read_bytes()))
        if g["bosses"] != observed["bosses"] or g["picks"] != r["picks"]:
            raise ValueError("changed base decisions")
        for row in decode(path):
            i, n = row["index"], row["n_classes"]
            if i <= j or row["dtype"] != 1 or n < 2:
                continue
            option = row["cat"][row["cls_tok"], 17]
            matches = [
                a
                for a, k in enumerate(row["cls_kind"])
                if k in (1, 2) and name(ids[option[a]][1]) == CARD
            ]
            if matches:
                break
        else:
            return None
        if len(matches) != 1:
            raise ValueError("ambiguous option")
        a = matches[0]
        battle = offset(g, i, True)
        scores = next(u[5] for u in g["probes51"] if u[0] == i)
        z = np.asarray(row["logits"], dtype=float)
        bare = z - penalty(scores) / 0.30
        p = softmax(z)
        result = {
            "legal": n,
            "actual": int(a == row["a"]),
            "before_search": float(softmax(bare)[a]),
            "after_search": float(p[a]),
            "original": observe(g["bosses"][str(battle)]),
        }
        grid = []
        for rep in range(REPEATS):
            cell = []
            for k in range(n):
                cut = [*g["trace54"][:i], [1, k, n]]
                trial = data.trace("Silent", seed, path, cut, rep + 500)
                if "cap" in trial or any(
                    trial["bosses"][str(l)] != g["bosses"][str(l)]
                    for l in range(battle)
                ):
                    raise ValueError("invalid branch")
                b = trial["bosses"][str(battle)]
                cell.append(observe(b))
            if not cell[a]["installed"]:
                raise ValueError("did not execute")
            grid.append(cell)
        for field in grid[0][0]:
            vals = np.array([[v[field] for v in row] for row in grid])
            result[field] = [float(vals[:, a].mean()), float((vals @ p).mean())]
        return result


def main():
    study = [r for r in play.read("joint")["Silent"] if CARD in r["usage"]]
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        items = [x for x in pool.map(one, study) if x is not None]
    ref = Path("results/graph128-opportunity.json")
    checks = json.loads(ref.read_text())["joint"]["data"][CARD]
    if (len(study), len(items)) != (checks["picked"], checks["legal"]):
        raise ValueError("opportunity counts")
    files = [
        ref,
        play.file("joint"),
        data.BIN,
        "g128_startup.py",
        "g128_data.py",
        "g128_play.py",
        "joyrm/settled30.py",
        "g56_policy.py",
    ]
    out = {
        "source": {str(k): digest(Path(k)) for k in files},
        "repetitions": REPEATS,
        "items": items,
    }
    Path("results/graph128-startup.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
