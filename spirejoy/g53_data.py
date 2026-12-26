"""Reservoir-sampled decision states with matched continuations for every legal option."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g52_more import header
from g52_play import BASE as OLD
from g53_screen import BASE, GROUPS, command, execute, origin, string
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

SPLIT = {"train": (146300000, 512), "panel": (146500000, 128)}
SCREEN = Path("results/graph53-screen.json")
REPS = 2


def source():
    d = json.loads(SCREEN.read_text())
    if d["origin"] != origin() or d["winner"] != "map":
        raise ValueError("development result changed")
    return {
        "screen": digest(SCREEN),
        "code": digest(Path(__file__)),
        "tuned": header("tunedplan52"),
        "reps": REPS,
    }


def tasks(k):
    s, n = SPLIT[k]
    return [(k, h, i) for i in range(s, s + n) for h in HEROES]


def path(t):
    k, h, s = t
    return BASE / k / f"{s}-{h}.npz"


def setup(h, s, mode="cal", dst="-", *, audit=False):
    cmd, env = command(h, s, name="search52", mode=mode, dst=dst, audit=audit)
    cmd[2] = OLD / "tuned/combat.e2ew"
    cmd[-1] = OLD / "tuned/build.e2ew"
    env["SPIRE_RELATION"] = str(OLD / "tuned/edges.json")
    return cmd, env


def collect(t):
    k, h, s = t
    with TemporaryDirectory(dir=BASE) as tmp:
        p = Path(tmp) / "rows"
        cmd, env = setup(h, s, "sweep", p)
        env.update(SPIRE_FORK53=string(GROUPS["map"]), SPIRE_REPS53=str(REPS))
        g, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
        if any(
            a["practice"]
            or a["retry"]
            or ("cap" in a and (a["cap"][0] != "turns" or a["won"]))
            for a in [g, *arms]
        ):
            raise ValueError(("cap or intervention", t))
        rows = [r for r in decode(p) if r["dtype"] == 9 and r["n_classes"] > 1]
        if not rows and not arms:
            return None
        i, act, _, _, n = arms[0]["fork"]
        if [a["fork"] for a in arms] != [
            [i, act, j, opt, n] for j in range(REPS) for opt in range(n)
        ]:
            raise ValueError("incomplete fork")
        r = next(r for r in rows if r["index"] == i)
        factual = arms[r["a"]]
        if n != r["n_classes"] or any(
            g[x] != factual[x] for x in ("bosses", "won", "deck", "floor")
        ):
            raise ValueError(("inconsistent replay", t, i))
        if k == "panel" and s < SPLIT[k][0] + 8:
            check = json.loads(execute(*setup(h, s)).stdout)
            if any(
                g[x] != check[x] for x in ("bosses", "won", "deck", "floor", "picks")
            ):
                raise ValueError("probing changed behavior")
        # The floor and the unobserved fight outcome are not a training target.
        # Exclude the entire matched menu rather than censoring one candidate.
        if any("cap" in a for a in arms):
            return "turn-cap"
        pay = []
        for a in arms:
            v = evaluate(a, full=True)
            pay.append([v["won"], v["joy"], v["cleared"], v["acts"], a["floor"]])
        selected = np.asarray(pay, dtype=float).reshape(REPS, n, 5)
        np.savez_compressed(path(t), **r, returns=selected, act=act)
        return digest(path(t))


def rows(k):
    manifest = json.loads((BASE / k / "complete.json").read_text())
    if manifest["source"] != source():
        raise ValueError("bank changed")
    for job, x in zip(tasks(k), manifest["hashes"], strict=True):
        if x in (None, "turn-cap"):
            continue
        p = path(job)
        if digest(p) != x:
            raise ValueError("inconsistent row")
        with np.load(p) as f:
            r = {k: v.item() if v.ndim == 0 else v for k, v in f.items()}
        yield dict(r, hero=job[1], opening=job[2])


def main(k, n):
    src = source()
    folder = BASE / k
    folder.mkdir(exist_ok=True)
    ids = []
    with ProcessPoolExecutor(n) as pool:
        for i, x in enumerate(pool.map(collect, tasks(k)), 1):
            ids.append(x)
            if not i % 128:
                print(k, i, flush=True)
    if src != source():
        raise ValueError("configuration changed")
    (folder / "complete.json").write_text(encode({"source": src, "hashes": ids}))


if __name__ == "__main__":
    for k in sys.argv[2:]:
        main(k, int(sys.argv[1]))
