"""Exploratory matched first-camp intervention with no policy or reward edits."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g65_panel import paired
from g84_play import BASE, TEST, settings, stamp
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

ROOT = BASE / "camp"
START = 209300000
COUNT = 256
REPS = 3


def collect(job):
    h, s, source = job
    out = ROOT / f"{h}-{s}.json"
    if out.exists():
        rec = json.loads(out.read_text())
        if rec["source"] != source or (rec["hero"], rec["opening"]) != (h, s):
            raise ValueError("changed input")
        return rec
    c, e = settings("strict", h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    rec = {"hero": h, "opening": s, "source": source, "status": "missing"}
    for j, (kind, chosen, n) in enumerate(g["trace54"]):
        if kind != 15 or n < 2:
            continue
        act = next(x[1] for x in reversed(g["gates54"]) if x[0] <= j)
        if act != 1:
            break
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "menu"
            c[5:7] = ["sweep", path, str(j)]
            e.update(SPIRE_FORK53="15", SPIRE_REPS53=str(REPS + 1))
            ref, *arms = map(json.loads, execute(c, e).stdout.splitlines())
            r = next(z for z in decode(path) if z["index"] == j)
        f = offset(g, j, False)
        if (
            r["a"] != chosen
            or r["n_classes"] != n
            or r["dtype"] != kind
            or ref["trace54"] != g["trace54"]
            or any(arms[chosen][k] != g[k] for k in ("bosses", "floor", "won", "deck"))
            or [a["fork"] for a in arms]
            != [[j, act, u, t, n] for u in range(REPS + 1) for t in range(n)]
            or any(
                a["practice"]
                or a["retry"]
                or any(a["bosses"][str(t)] != g["bosses"][str(t)] for t in range(f))
                for a in arms
            )
        ):
            raise ValueError("not the same menu")
        ids = r["cat"][r["cls_tok"], 17].tolist()
        if sorted(ids) != [1574, 1575]:
            rec["status"] = "other"
        elif any("cap" in a for a in arms):
            rec["status"] = "cap"
        else:
            z = r["logits"].astype(float)
            p = np.exp(z - z.max())
            y = [evaluate(a, full=True) for a in arms[n:]]
            values = np.array(
                [[a["joy"], float(a["acts"] >= 1), float(a["won"])] for a in y]
            ).reshape(REPS, n, 3)
            rec.update(
                status="ok",
                p=float(p[ids.index(1574)] / p.sum()),
                values=values[:, [ids.index(1574), ids.index(1575)]].tolist(),
            )
        break
    out.write_text(encode(rec))
    return rec


def summary(items):
    valid = [r for r in items if r["status"] == "ok"]
    p = np.array([r["p"] for r in valid])
    y = np.array([r["values"] for r in valid])
    avg = y.mean(1)
    gap = avg[:, 0] - avg[:, 1]
    d = y[:, :, 0, 1] - y[:, :, 1, 1]
    return {
        "n": len(valid),
        "counts": Counter(r["status"] for r in items),
        "rest_prob": paired(p),
        "rest_better": int((gap[:, 1] > 0).sum()),
        "smith_better": int((gap[:, 1] < 0).sum()),
        "different_stream_sign": int(((d.max(1) > 0) & (d.min(1) < 0)).sum()),
        "scores": {
            k: {
                "rest": paired(avg[:, 0, i]),
                "smith": paired(avg[:, 1, i]),
                "diff": paired(gap[:, i]),
                "policy_vs_uniform": paired((p - 0.5) * gap[:, i]),
            }
            for i, k in enumerate(("joy", "boss", "win"))
        },
    }


def main(n):
    ROOT.mkdir(exist_ok=True)
    ids = range(START, START + COUNT)
    if set(ids).intersection(TEST):
        raise ValueError("holdout overlap")
    source = {"actor": stamp("strict"), "code": digest(Path(__file__))}
    with ProcessPoolExecutor(n) as pool:
        rows = list(pool.map(collect, [(h, s, source) for s in ids for h in HEROES]))
    report = {
        **source,
        "reps": REPS,
        "heroes": {h: summary([r for r in rows if r["hero"] == h]) for h in HEROES},
    }
    Path("results/graph84-camp.json").write_text(encode(report) + "\n")
    print(report["heroes"])


if __name__ == "__main__":
    main(int(sys.argv[1]))
