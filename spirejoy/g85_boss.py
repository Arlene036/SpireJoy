"""Check whether winning a difficult fight lowers terminal mean JoyRM.

At the first real decision of a held-out encounter, replay every legal move.
Discard the stream that supplied the sampled run. Compare opposite outcomes
within a replica, then average within opening so large menus have one vote.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g85_eval import file, read
from g85_play import BASE, TEST, settings, stamp
from joyrm.settled30 import credit, evaluate, scalar, window
from v8_collect import digest

ROOT = BASE / "barrier"
REPS = 2
ROOMS = ("elite", "boss")
PER_BLOCK = 16


def metrics(g, f):
    b = g["bosses"][str(f)]
    j = evaluate(g, full=True)["joy"]
    total = scalar(credit(b, limit=window(b, True))[0])
    through = sum(
        scalar(credit(g["bosses"][str(k)], limit=window(g["bosses"][str(k)], True))[0])
        for k in range(f + 1)
    ) / (f + 1)
    if not b["cleared"] and abs(j - through) > 1e-8:
        raise ValueError("unexpected fights after defeat")
    return [int(b["cleared"]), j, total, through, j - through, int(g["won"])]


def process(job):
    r, room, lock = job
    h, s = r["hero"], r["opening"]
    path = ROOT / f"{h}-{s}-{room}.json"
    if path.exists():
        out = json.loads(path.read_text())
        if out["lock"] != lock:
            raise ValueError("data changed")
        return out
    out = {"lock": lock, "hero": h, "room": room, "status": "missing"}
    c, e = settings("strict", h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if any(g[k] != r[k] for k in ("floor", "picks", "won")):
        raise ValueError("changed evaluation")
    start, _, _, f, _ = next(v for v in g["gates54"] if v[1] == 1 and v[4] == room)
    finish = next((x[0] for x in g["gates54"] if x[0] > start), len(g["trace54"]))
    for at in range(start, finish):
        k, idx, n = g["trace54"][at]
        if n < 2 or k not in (1, 2):
            continue
        with TemporaryDirectory() as tmp:
            c[5:7] = ["sweep", Path(tmp) / "move", str(at)]
            e.update(SPIRE_FORK53="1,2", SPIRE_REPS53=str(REPS + 1))
            main, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        if (
            main["trace54"] != g["trace54"]
            or any(g[t] != arms[idx][t] for t in ("won", "floor", "bosses", "deck"))
            or [a["fork"] for a in arms]
            != [[at, 1, u, i, n] for u in range(REPS + 1) for i in range(n)]
            or any(
                a["retry"]
                or a["practice"]
                or a["bosses"][str(f)]["room"] != room
                or any(a["bosses"][str(i)] != g["bosses"][str(i)] for i in range(f))
                for a in arms
            )
        ):
            raise ValueError("changed root")
        if any("cap" in a for a in arms):
            out["status"] = "capped"
        else:
            y = [metrics(a, f) for a in arms[n:]]
            out.update(status="ok", values=np.asarray(y).reshape(REPS, n, -1).tolist())
        break
    path.write_text(encode(out))
    return out


def split(y):
    differences = []
    for row in y:
        win = row[:, 0] > 0
        if win.any() and not win.all():
            a, b = row[win][:, None, 1:], row[~win][None, :, 1:]
            gap = (a - b).reshape(-1, 5)
            j, local, through, later, w = gap.T
            if not np.allclose(j, through + later):
                raise ValueError("bad decomposition")
            differences.append(
                [
                    *gap.mean(0),
                    np.mean(j < 0),
                    np.mean((j < 0) & (local > 0)),
                    np.mean(j + w < 0),
                ]
            )
    if differences:
        return np.mean(differences, axis=0)
    return None


def summary(items):
    vals = [np.asarray(i["values"]) for i in items if i["status"] == "ok"]
    pairs = [v for y in vals if (v := split(y)) is not None]
    names = (
        "joy",
        "this_fight",
        "through",
        "after",
        "wins",
        "lost_to_loss",
        "reversed",
        "reward_lost",
    )
    return {
        "sampled": len(items),
        "menus": len(vals),
        "options": sum(y.shape[1] for y in vals),
        "mixed": len(pairs),
        "wins": int(sum(y[:, :, 5].sum() for y in vals)),
        "metrics": {
            k: paired(col)
            for k, col in zip(names, zip(*pairs, strict=True), strict=True)
        }
        if pairs
        else {},
    }


def main(n):
    lock = {
        "source": digest(Path(__file__)),
        "cohort": digest(file("strict")),
        "actor": stamp("strict"),
        "rm": digest(Path("joyrm/settled30.py")),
    }
    ROOT.mkdir(exist_ok=True)
    jobs = []
    for rows in read("strict").values():
        for room in ROOMS:
            for i in range(0, len(TEST), 250):
                eligible = [r for r in rows[i : i + 250] if r["met_" + room]]
                jobs.extend((r, room, lock) for r in eligible[:PER_BLOCK])
    results = []
    with ProcessPoolExecutor(n) as pool:
        for i, rec in enumerate(pool.map(process, jobs)):
            results.append(rec)
            if (i + 1) % 32 == 0:
                print(i + 1, flush=True)
    groups = {
        h: {
            room: summary([r for r in results if r["hero"] == h and r["room"] == room])
            for room in ROOMS
        }
        for h in HEROES
    }
    Path("results/graph85-barrier.json").write_text(
        encode({"lock": lock, "heroes": groups}) + "\n"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
