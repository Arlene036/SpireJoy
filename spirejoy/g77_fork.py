"""Development only. Replay all legal opening moves at 128 training boss states."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g56_policy import offset as bonus
from g57_context import soft
from g65_panel import paired
from g76_play import settings, stamp
from g76_schedule import PLAN, PRE
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_data import decode

ROOT = Path("runs/g77/dev")
REPS = 4


def replay(job):
    source, (h, s, k, cut, _) = job
    path = ROOT / f"{h}-{s}.json"
    if path.exists():
        obj = json.loads(path.read_text())
        if obj["source"] != source or obj["opening"] != s or obj["hero"] != h:
            raise ValueError("stale development")
        return obj
    c, e = settings("base", h, s, False)
    n = len(cut)
    e.update(
        SPIRE_PREFIX62=encode(cut),
        SPIRE_FORK53="1,2",
        SPIRE_REPS53=str(REPS),
        SPIRE_TRAIL54="1",
        SPIRE_STREAM="770095",
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        p = Path(tmp) / "roll.bin"
        c[5:7] = ["sweep", p, str(n)]
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        r = next(x for x in decode(p) if x["index"] == n)
    f = offset(g, n, True)
    m = r["n_classes"]
    act = 1 if k == "entry" else 2
    if (
        g["trace54"][:n] != cut
        or g["restart62"] != n
        or not r["is_combat"]
        or m < 2
        or [a["fork"] for a in arms]
        != [[n, act, i, j, m] for i in range(REPS) for j in range(m)]
        or any(
            arms[r["a"]][key] != g[key] for key in ("bosses", "deck", "floor", "won")
        )
        or any(
            a["practice"] or a["retry"] or ("cap" in a and a["cap"][0] != "turns")
            for a in arms
        )
    ):
        raise ValueError("invalid restoration or sweep")
    (probe,) = [p for p in g["probes51"] if p[0] == n]
    y = []
    for a in arms:
        b = a["bosses"][str(f)]
        if (
            b["room"] != "boss"
            or b["act"] != act
            or b["boss"] != g["bosses"][str(f)]["boss"]
        ):
            raise ValueError("changed boss")
        score = scalar(credit(b, limit=window(b, True))[0])
        y.append([int(b["cleared"]), score, int(a["won"])])
    obj = {
        "source": source,
        "opening": s,
        "hero": h,
        "act": act,
        "m": m,
        "values": y,
        "logits": r["logits"].tolist(),
        "bonus": bonus(probe[5]).tolist(),
    }
    path.with_suffix(".tmp").write_text(encode(obj))
    path.with_suffix(".tmp").replace(path)
    return obj


def best(y):
    z = np.isclose(y, y.max(), rtol=0, atol=1e-8)
    return z / z.sum()


def contrasts(r):
    m = r["m"]
    y = np.array(r["values"]).reshape(REPS, m, 3)
    z = np.array(r["logits"])
    b = np.array(r["bonus"])
    p = soft(z)
    avg = y.mean(0)
    first, last = y[:2].mean(0), y[2:].mean(0)
    effects = {
        "versus_uniform": (p - 1 / m) @ avg,
        "versus_network": (p - soft(z - b)) @ avg,
        "harder_search": (soft(z + b) - p) @ avg,
        "softer_search": (soft(z - 0.5 * b) - p) @ avg,
        "argmax": (best(z) - p) @ avg,
        "oracle": (best(avg[:, 0]) - p) @ avg,
    }
    for name, j in (("fight", 0), ("joy", 1)):
        effects[name] = (
            (best(first[:, j]) - p) @ last + (best(last[:, j]) - p) @ first
        ) / 2
    incorrect = all((best(b) @ a[:, 0]) < a[:, 0].max() - 1e-8 for a in (first, last))
    both = (
        (first[:, 0] > best(b) @ first[:, 0]) & (last[:, 0] > best(b) @ last[:, 0])
    ).any()
    return effects, int(incorrect), int(both), int(np.ptp(avg[:, 0]) > 0)


def main(n):
    ROOT.mkdir(exist_ok=True, parents=True)
    source = {
        "policy": stamp("base"),
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "reps": REPS,
    }
    jobs = [
        (source, x)
        for b in json.loads(PLAN.read_text())[PRE:]
        for x in b
        if x[2] in ("entry", "fight")
    ]
    if len({x[1] for _, x in jobs}) != 128:
        raise ValueError("coverage")
    data = []
    with ProcessPoolExecutor(n) as pool:
        for i, r in enumerate(pool.map(replay, jobs), 1):
            data.append(r)
            if i % 16 == 0:
                print(i, flush=True)
    report = {"source": source, "heroes": {}}
    for h in HEROES:
        rows = [r for r in data if r["hero"] == h]
        items = list(map(contrasts, rows))
        report["heroes"][h] = {
            "n": len(rows),
            "options": sum(r["m"] for r in rows),
            "runs": sum(len(r["values"]) for r in rows),
            "wins": sum(y[-1] for r in rows for y in r["values"]),
            "lower_twice": sum(x[1] for x in items),
            "same_alternative": sum(x[2] for x in items),
            "varies": sum(x[3] for x in items),
            "delta": {
                k: {
                    name: paired([v[0][k][j] for v in items])
                    for j, name in enumerate(("clear", "joy", "won"))
                }
                for k in items[0][0]
            },
        }
    Path("results/graph77-fork.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
