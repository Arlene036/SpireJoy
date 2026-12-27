"""Two continuations of the very same offered actions. No panel signal is used for fitting."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode, identity
from g27_graph import COEFS
from g53_screen import execute
from g55_bank import FIELDS, offset, pay
from g57_context import soft
from g58_attribute import split
from g65_play import settings
from g65_policy import BASE, info, path
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

ROOTS = range(170700000, 170700096)
REPS = 3
KEYS = ("full", "mixed")
NAMES = ("reward", "joy", "win", "clear1", "boss", "chain", "flow", "reuse")
FOLDER = BASE / "panel"


def root(h, s):
    cmd, env = settings("base", h, s, False)
    env["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(cmd, env).stdout)
    if g["practice"] or g["retry"]:
        raise ValueError("invalid root")
    # Select the first, second, third or fourth eligible menu by opening index.
    menus = [
        x
        for x in g["picks"]
        if len(x[2]) > 1
        and sum(k == 18 for k, _ in x[2]) == 1
        and all(k in (17, 18) for k, _ in x[2])
    ]
    ordinal = (s - ROOTS.start) % 4
    if len(menus) <= ordinal:
        return None
    act, _, offer, _, index = menus[ordinal]
    return act, offer, g["trace54"][:index]


def suffix(k, h, s, start, file):
    act, offer, cut = start
    j, n = len(cut), len(offer)
    cmd, env = settings(k, h, s, False)
    cmd[5:7] = ["sweep", file, str(j)]
    env.update(
        SPIRE_TRAIL54="1",
        SPIRE_PREFIX62=encode(cut),
        SPIRE_FORK53="10",
        SPIRE_REPS53=str(REPS),
    )
    g, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
    v = next(x for x in decode(file) if x["index"] == j)
    if (
        g["trace54"][:j] != cut
        or g["restart62"] != j
        or v["dtype"] != 10
        or next(x[2] for x in g["picks"] if x[-1] == j) != offer
        or [x["fork"] for x in arms]
        != [[j, act, u, i, n] for u in range(REPS) for i in range(n)]
        or any(g[t] != arms[v["a"]][t] for t in ("bosses", "won", "floor", "deck"))
    ):
        raise ValueError("fork mismatch")
    if any(x["practice"] or x["retry"] for x in [g, *arms]):
        raise ValueError("retry")
    if any("cap" in x for x in [g, *arms]):
        return None
    f = offset(g, j, False)
    if any(x["bosses"][str(i)] != g["bosses"][str(i)] for i in range(f) for x in arms):
        raise ValueError("prefix drift")
    q = np.array([pay(x, f) for x in arms]).reshape(REPS, n, len(FIELDS))
    lengths = [len(x["bosses"]) - f for x in arms]
    common = min(3, min(lengths))
    same = [
        evaluate(
            {
                "won": x["won"],
                "bosses": {str(i): x["bosses"][str(i)] for i in range(f, f + common)},
            },
            full=True,
        )["joy"]
        for x in arms
    ]
    b = next(x for x in g["kg"] if x[0] == j)
    np.testing.assert_allclose(v["logits"], b[5], atol=1e-5)
    # The runner logs the difference of two float32 logits. Recover the
    # weight-independent graph offset from the common features instead.
    bias = np.asarray(b[4]) @ COEFS["strong"]
    np.testing.assert_allclose(b[2], bias, atol=5e-6, rtol=0)
    if k == "full":
        np.savez_compressed(FOLDER / f"{h}-{s}.npz", **v, edge=np.asarray(b[4]))
    return {
        "prefix": f,
        "common": common,
        "future_count": np.reshape(lengths, (REPS, n)).tolist(),
        "future_j": np.reshape(same, (REPS, n)).tolist(),
        "z": b[5],
        "bias": bias.tolist(),
        "state": [b[1], b[4]],
        "outcomes": q.tolist(),
    }


def collect(job):
    h, s = job
    file = FOLDER / f"{h}-{s}.json"
    if file.exists():
        return digest(file)
    data = {"hero": h, "seed": s, "status": "missing"}
    start = root(h, s)
    if start:
        with TemporaryDirectory() as tmp:
            a = {k: suffix(k, h, s, start, Path(tmp) / k) for k in KEYS}
        if None in a.values():
            data["status"] = "cap"
        else:
            if (
                a["full"]["state"] != a["mixed"]["state"]
                or a["full"]["bias"] != a["mixed"]["bias"]
            ):
                raise ValueError("different states")
            data.update(
                status="ok",
                tokens=digest(FOLDER / f"{h}-{s}.npz"),
                skip=[k == 18 for k, _ in start[1]],
                actors=a,
            )
    file.with_suffix(".tmp").write_text(encode(data))
    file.with_suffix(".tmp").replace(file)
    return digest(file)


def paired(x):
    x = np.asarray(x)
    rng = np.random.default_rng(650012)
    bound = np.quantile(
        x[rng.integers(len(x), size=(3000, len(x)))].mean(1), [0.025, 0.975]
    )
    return [float(x.mean()), *bound.tolist()]


def table(rows, extra=False):
    count = len(rows)
    data = [r for r in rows if r["status"] == "ok"]
    out = {
        "roots": count,
        "n": len(data),
        "caps": sum(r["status"] == "cap" for r in rows),
        "branches": sum(len(r["skip"]) * REPS * 2 for r in data),
    }
    for k in KEYS:
        stats = []
        shifts = []
        contrasts = [("full", "mixed"), ("full", "off"), ("boost", "full")]
        if extra:
            contrasts += [
                ("explore", "resume"),
                ("full", "win"),
                ("full", "bare"),
                ("off", "bare"),
            ]
        for r in data:
            a = r["actors"]
            z = {key: np.asarray(v["z"]) for key, v in a.items()}
            if extra:
                z.update(r["extra"])
            bias = np.asarray(a["full"]["bias"])
            z.update(off=z["full"] - bias, boost=z["full"] + 3 * bias)
            x = np.array(a[k]["outcomes"])
            q = np.stack(
                [
                    x[:, :, :2].mean(2) if f == "reward" else x[:, :, FIELDS.index(f)]
                    for f in NAMES
                ],
                axis=2,
            )
            skip = np.array(r["skip"])
            d = q[:, skip, 0].ravel() - q[:, ~skip, 0].mean(1)
            state = {
                "gap": d.mean(),
                "positive": int((d > 1e-8).all()),
                "negative": int((d < -1e-8).all()),
            }
            for i, m in enumerate(NAMES):
                state["skip_" + m] = float(
                    (q[:, skip, i].ravel() - q[:, ~skip, i].mean(1)).mean()
                )
            if "common" in a[k]:
                for f in ("future_count", "future_j"):
                    u = np.array(a[k][f])
                    state[f] = float((u[:, skip].ravel() - u[:, ~skip].mean(1)).mean())
                state["empty"] = float(a[k]["common"] == 0)
            for key in (*KEYS, *(("explore", "resume") if extra else ())):
                state[key] = soft(z[key])[skip].item()
            stats.append(state)
            shifts.append([split(skip, z[l], z[b], q.mean(0)) for l, b in contrasts])
        arr = np.asarray(shifts)
        result = {f: paired([x[f] for x in stats]) for f in stats[0]}
        for tag in ("positive", "negative"):
            eligible = [r for r in stats if r[tag]]
            result[tag] = {
                "n": len(eligible),
                **{
                    v: paired([x[v] for x in eligible])
                    for v in (*KEYS, *(("explore", "resume") if extra else ()))
                    if eligible
                },
            }
        for i, name in enumerate(a + "-" + b for a, b in contrasts):
            result[name] = {
                f: {
                    key: paired(arr[:, i, j, col])
                    for j, key in enumerate(("all", "skip", "ranking"))
                }
                for col, f in enumerate(NAMES)
            }
        out[k] = result
    return out


def main(n):
    FOLDER.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "actors": {k: identity(path(k)) for k in (*KEYS, "base")},
        "sources": {k: info(k)["history"] for k in KEYS},
    }
    lock = FOLDER / "stamp.json"
    if lock.exists() and json.loads(lock.read_text()) != stamp:
        raise ValueError("incompatible cache")
    lock.write_text(encode(stamp))
    with ProcessPoolExecutor(n) as pool:
        files = list(pool.map(collect, [(h, s) for s in ROOTS for h in HEROES]))
    result = {"stamp": stamp, "order": files, "streams": REPS}
    for h in HEROES:
        result[h] = table(
            [json.loads((FOLDER / f"{h}-{s}.json").read_text()) for s in ROOTS]
        )
        print(h, result[h]["n"], result[h]["branches"], flush=True)
    Path("results/graph65-panel.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
