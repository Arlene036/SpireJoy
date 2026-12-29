"""Post-training only. Separate first legal play from later use in low-count cohorts."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g53_screen import execute
from g54_choices import events_after, result
from g56_policy import offset
from g80_eval import file, read, settings
from v8_collect import digest
from v9_data import decode

REPS = 4


def probability(z, hit):
    p = np.exp(z - np.max(z))
    return float(p[hit].sum() / p.sum())


def play(job):
    h, r, k, ids = job
    cmd, env = settings("full", h, r["opening"], False)
    env.update(SPIRE_FORK53="1", SPIRE_REPS53=str(REPS + 1), SPIRE_TRAIL54="1")
    meta = {
        "hero": h,
        "card": k,
        "draw": "draw" in r["usage"][k],
        "play": "play" in r["usage"][k],
    }
    with TemporaryDirectory() as temp:
        p = Path(temp) / "row"
        cmd[5:7] = ["trace-cal", p]
        g = json.loads(execute(cmd, env).stdout)
        if any(r[m] != g[m] for m in ("won", "picks", "floor")):
            raise ValueError("different game")
        start = min(
            i
            for _, _, cards, a, i in g["picks"]
            if cards[a][0] == 17 and cards[a][1] in ids
        )
        for row in decode(p):
            j = row["index"]
            if j <= start or row["dtype"] != 1:
                continue
            hit = np.isin(row["cat"][row["cls_tok"], 17], ids) & np.isin(
                row["cls_kind"], [1, 2]
            )
            if not hit.any():
                continue
            if hit.all():
                return dict(meta, status="forced")
            _, fight, turn, _, act, table, _, override = next(
                x for x in g["probes51"] if x[0] == j
            )
            n = len(hit)
            a = row["a"]
            cmd[5:7] = ["sweep", p, str(j)]
            ref, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
            if (
                override is not None
                or ref["trace54"] != g["trace54"]
                or [b["fork"] for b in arms]
                != [[j, act, u, i, n] for u in range(REPS + 1) for i in range(n)]
                or any(v["practice"] or v["retry"] for v in arms)
                or any(g[m] != arms[a][m] for m in ("won", "deck", "bosses", "floor"))
            ):
                raise ValueError("failed replay")
            z = np.asarray(row["logits"], dtype=float)
            meta.update(
                actions=n,
                targets=int(hit.sum()),
                chosen=bool(hit[a]),
                turn=turn,
                sampled_p=probability(z, hit),
                raw_p=probability(z - offset(table), hit),
            )
            if any("cap" in v for v in arms):
                return dict(meta, status="cap")
            # Hold out the original stream. Compare with the policy conditional on doing something else.
            p_other = np.exp(z[~hit] - np.max(z[~hit]))
            p_other /= p_other.sum()
            p_hit = np.exp(z[hit] - np.max(z[hit]))
            p_hit /= p_hit.sum()
            trials = arms[n:]
            y = (
                np.asarray([result(v, fight) for v in trials])
                .reshape(REPS, n, 5)
                .mean(0)
            )
            proof = [
                events_after(v["bosses"][str(fight)], k)
                for i, v in enumerate(trials)
                if hit[i % n]
            ]
            if None in proof:
                raise ValueError("play event missing")
            return dict(
                meta,
                status="ok",
                delta=(p_hit @ y[hit] - p_other @ y[~hit]).tolist(),
                plays=len(proof),
                marked=sum(x["proven_mark"] > 0 for x in proof),
            )
    return dict(meta, status="no_window")


def main(workers):
    panel = Path("results/graph80-settlement.json")
    summary = json.loads(panel.read_text())
    if summary["data"] != digest(file("full")):
        raise ValueError("changed evaluation")
    vocab = load_vocab()
    jobs = []
    for h, rs in read("full").items():
        for k, x in summary["heroes"][h].items():
            if x["runs"] > 40:
                continue
            ids = [
                i
                for i, (kind, name) in vocab.items()
                if kind == "card" and name.removesuffix("_CARD") == k
            ]
            subset = [r for r in rs if "picked" in r["usage"].get(k, [])]
            if len(subset) != x["runs"]:
                raise ValueError("wrong cohort")
            jobs.extend((h, r, k, ids) for r in subset)
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(play, jobs))
    doc = {
        "panel": digest(panel),
        "code": digest(Path(__file__)),
        "reps": REPS,
        "rows": rows,
        "delta_fields": ["fight", "acts", "win", "J", "floor"],
    }
    Path("results/graph80-activation.json").write_text(encode(doc) + "\n")
    print(len(rows))


if __name__ == "__main__":
    main(int(sys.argv[1]))
