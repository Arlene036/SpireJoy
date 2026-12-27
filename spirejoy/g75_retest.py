"""Do two agreed skip advantages survive four unused streams on the same menu?

This post-hoc test is never an input to either optimization stage. Run the full
menu again, reproduce the original two arms per action, and exclude all three
streams involved in screening, including the one used to find the fork.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import FIELDS, offset, pay
from g65_panel import paired
from g75_panel import COUNT, ROOT, START
from g75_play import BASE, settings, stamp
from v8_collect import digest

N = 4


def compare(take, logits, data):
    take = np.asarray(take, dtype=bool)
    logits = np.asarray(logits)
    if (
        take.sum() < 2
        or (~take).sum() != 1
        or logits.shape != take.shape
        or data.shape != (2 + N, len(take), len(FIELDS))
        or not np.isfinite(data).all()
    ):
        raise ValueError("incomplete retest")
    z = logits[take]
    p = np.exp(z - z.max())
    gap = data[:, ~take, :][:, 0] - np.einsum(
        "ijk,j->ik", data[:, take, :], p / p.sum()
    )
    group = (
        "skip"
        if (gap[:2, 1] > 1e-8).all()
        else "take"
        if (gap[:2, 1] < -1e-8).all()
        else "split"
    )
    return {
        "group": group,
        "initial": float(gap[:2, 1].mean()),
        "fresh": gap[2:].mean(0).tolist(),
        "payoff": data[2:].mean(0).tolist(),
        "positive": int((gap[2:, 1] > 1e-8).sum()),
        "dominates": bool(
            (
                data[:2, ~take, 1] > data[:2, take, 1].max(axis=1, keepdims=True) + 1e-8
            ).all()
        ),
    }


def one(job):
    h, s, meta = job
    f = ROOT / f"{h}-{s}.json"
    row = json.loads(f.read_text())
    if row["source"] != meta or (h, s) != (row["hero"], row["opening"]):
        raise ValueError("wrong source")
    if row["status"] != "ok":
        return None
    save = BASE / "retest" / f.name
    lock = [digest(f), digest(Path(__file__))]
    if save.exists():
        r = json.loads(save.read_text())
        if r["lock"] != lock:
            raise ValueError("changed retest")
        return r["result"]
    if digest(f.with_suffix(".npz")) != row["snapshot"]:
        raise ValueError("snapshot drift")
    with np.load(f.with_suffix(".npz"), allow_pickle=False) as z:
        j = int(z["index"].item())
        picked = int(z["a"].item())
    n = len(row["take"])
    c, e = settings("full", h, s, False)
    e.update(SPIRE_FORK53="10", SPIRE_REPS53=str(N + 3), SPIRE_TRAIL54="1")
    with TemporaryDirectory() as tmp:
        c[5:7] = ["sweep", Path(tmp) / "retest", str(j)]
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    if (
        [r["fork"] for r in arms]
        != [[j, row["act"], u, i, n] for u in range(N + 3) for i in range(n)]
        or any(g[t] != arms[picked][t] for t in ("deck", "bosses", "won", "floor"))
        or any(x["retry"] or x["practice"] or x["restart62"] for x in [g, *arms])
    ):
        raise ValueError("unmatched arms")
    start = offset(g, j, False)
    if any(
        x["bosses"][str(i)] != g["bosses"][str(i)] for x in arms for i in range(start)
    ):
        raise ValueError("different history")
    if any("cap" in a for a in arms):
        r = {"cap": True}
    else:
        v = np.array([pay(x, start) for x in arms[n:]]).reshape(N + 2, n, -1)
        if not np.allclose(v[:2], row["returns"], rtol=0, atol=1e-9):
            raise ValueError("failed to reproduce screening set")
        r = compare(row["take"], row["scores"], v)
    save.write_text(encode({"lock": lock, "result": r}))
    return r


def summarize(rows):
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "screen": paired([v["initial"] for v in rows]),
        "positive": sum(v["positive"] for v in rows),
        "mean_positive": sum(v["fresh"][1] > 1e-8 for v in rows),
        "effects": {
            key: paired([v["fresh"][i] for v in rows]) for i, key in enumerate(FIELDS)
        },
    }


def main(workers):
    path = Path("results/graph75-panel.json")
    ref = json.loads(path.read_text())
    if ref["source"]["actor"] != stamp("full"):
        raise ValueError("policy changed")
    (BASE / "retest").mkdir(exist_ok=True)
    out = {
        "code": digest(Path(__file__)),
        "panel": digest(path),
        "reps": N,
        "heroes": {},
    }
    with ProcessPoolExecutor(workers) as pool:
        for h in HEROES:
            r = [
                x
                for x in pool.map(
                    one, [(h, s, ref["source"]) for s in range(START, START + COUNT)]
                )
                if x
            ]
            if len(r) != ref["heroes"][h]["n"]:
                raise ValueError("missing rows")
            data = [x for x in r if not x.get("cap")]
            out["heroes"][h] = {
                "caps": len(r) - len(data),
                "all": summarize(data),
                "best": summarize([x for x in data if x["dominates"]]),
                **{
                    k: summarize([x for x in data if x["group"] == k])
                    for k in ("skip", "split", "take")
                },
            }
            print(h, len(data), flush=True)
    Path("results/graph75-retest.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
