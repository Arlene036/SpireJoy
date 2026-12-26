"""Post hoc only. Test the first opportunity after acquisition in a fixed test run."""

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g54_eval import execute, file, read, settings
from g54_usage import REPORT
from joyrm.settled30 import evaluate, trace, window
from v8_collect import digest
from v9_data import decode

REPS = 4


def result(g, f):
    b = g["bosses"][str(f)]
    v = evaluate(g, full=True)
    return [int(b["cleared"]), v["acts"], v["won"], v["joy"], g["floor"]]


def events_after(b, name):
    seq = [v[3] for _, v in b["events"]]
    first = next(
        (
            i
            for i, e in enumerate(seq)
            if e[0] == "play" and e[2].removesuffix("_CARD") == name and not e[3]
        ),
        None,
    )
    if first is None:
        return None
    later = seq[first + 1 :]
    edges = trace(b, limit=window(b, True))[1]
    return {
        "proven_mark": sum(
            source == first and kind == "marked" for source, _, kind in edges
        ),
        "discard_events": sum(e[0] == "discard" for e in later),
        "autoplay_events": sum(e[0] == "play" and e[3] for e in later),
        "discard_to_auto": sum(
            x[0] == "discard" and y[0] == "play" and x[1] == y[1] and y[3]
            for x, y in itertools.pairwise(later)
        ),
    }


def compare(job, *, configure=settings, sampled=False):
    h, r, n, ids = job
    cmd, env = configure("full", h, r["opening"], False)
    env.update(SPIRE_FORK53="1,2", SPIRE_REPS53=str(REPS), SPIRE_TRAIL54="1")
    with TemporaryDirectory() as t:
        p = Path(t) / "first.bin"
        cmd[5:7] = ["trace-cal", p]
        g = json.loads(execute(cmd, env).stdout)
        if any(r[k] != g[k] for k in ("picks", "won", "floor")):
            raise ValueError("factual mismatch")
        start = min(
            i
            for _, _, opts, c, i in g["picks"]
            if opts[c][0] == 17 and opts[c][1] in ids
        )
        for v in decode(p):
            j = v["index"]
            if j <= start or v["dtype"] != 1:
                continue
            hit = np.isin(v["cat"][v["cls_tok"], 17], ids) & np.isin(
                v["cls_kind"], [1, 2]
            )
            if not hit.any():
                continue
            if v["n_classes"] < 2:
                return [n, h, "forced"]
            _, f, turn, _, act, table, _, picked = next(
                x for x in g["probes51"] if x[0] == j
            )
            if sampled:
                if picked is not None:
                    raise ValueError("unrequested action override")
                picked = int(v["a"])
            cmd[5:7] = ["sweep", p, str(j)]
            b, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
            m = len(hit)
            if (
                b["trace54"] != g["trace54"]
                or v["a"] != picked
                or [x["fork"] for x in arms]
                != [[j, act, z, u, m] for z in range(REPS) for u in range(m)]
                or any("cap" in x or x["retry"] or x["practice"] for x in arms)
                or any(
                    arms[picked][k] != b[k] for k in ("deck", "won", "floor", "bosses")
                )
            ):
                raise ValueError("branch mismatch")
            matrix = np.asarray([result(x, f) for x in arms]).reshape(REPS, m, 5)
            by = matrix.mean(0)
            # Average all targets, never pick the best target in hindsight.
            vals = by[hit].mean(0)
            q = np.asarray(table).mean(0)
            logs = [
                events_after(x["bosses"][str(f)], n)
                for i, x in enumerate(arms)
                if hit[i % m]
            ]
            if None in logs:
                raise ValueError("forced play missing")
            control = [events_after(x["bosses"][str(f)], n) for x in arms[picked::m]]
            return [
                n,
                h,
                {
                    "act": act,
                    "turn": turn,
                    "actions": m,
                    "targets": int(hit.sum()),
                    "observed": bool(hit[picked]),
                    "q_delta": float(q[hit].max() - q[picked]),
                    "actor_top": bool(hit[v["logits"].argmax()]),
                    "forced_mean": vals.tolist(),
                    "played_mean": by[picked].tolist(),
                    "others_mean": by[~hit].mean(0).tolist() if not hit.all() else None,
                    "target_traces": len(logs),
                    "proven_mark": sum(e["proven_mark"] > 0 for e in logs),
                    "later_in_control": sum(e is not None for e in control),
                    "recorded": sum(e is not None for e in logs),
                    **{
                        k: sum(e[k] > 0 for e in logs if e is not None)
                        for k in (
                            "discard_events",
                            "autoplay_events",
                            "discard_to_auto",
                        )
                    },
                },
            ]
    return [n, h, "no_window"]


def main(n):
    vocab = load_vocab()
    ids = {
        k: [
            i
            for i, (t, v) in vocab.items()
            if t == "card" and v.removesuffix("_CARD") == k
        ]
        for k in REPORT
    }
    tasks = [
        (h, r, k, ids[k])
        for h, rs in read("full").items()
        for r in rs
        for k in REPORT
        if "picked" in r["usage"].get(k, [])
    ]
    with ProcessPoolExecutor(n) as pool:
        rows = list(pool.map(compare, tasks))
    info = {
        "source": digest(file("full")),
        "reps": REPS,
        "fields": ["fight", "acts", "win", "J", "floor"],
        "rows": rows,
    }
    Path("results/graph54-choices.json").write_text(encode(info) + "\n")
    print(len(rows))


if __name__ == "__main__":
    main(int(sys.argv[1]))
