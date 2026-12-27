"""Previously selected audit state. No training reads this module or its observations."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g53_screen import execute
from g54_choices import events_after, result
from g56_policy import offset
from g62_eval import read, settings
from g62_followup import CARD
from g63_pilot import setup
from g63_play import ARMS, folder
from g63_search import score
from v8_collect import digest
from v9_data import decode

N = 32


def root(p):
    vocab = load_vocab()
    ids = {
        i
        for i, (t, v) in vocab.items()
        if t == "card" and v.removesuffix("_CARD") == CARD
    }
    (r,) = [
        x
        for x in read("full")["Silent"]
        if any(o[a][0] == 17 and o[a][1] in ids for _, _, o, a, _ in x["picks"])
    ]
    cut = min(i for _, _, o, a, i in r["picks"] if o[a][0] == 17 and o[a][1] in ids)
    c, e = settings("full", "Silent", r["opening"], False)
    c[5:7] = ["trace-cal", p]
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if any(g[k] != r[k] for k in ("picks", "won", "floor")):
        raise ValueError("failed factual replay")
    prior = json.loads(Path("results/graph62-followup.json").read_text())
    for v in decode(p):
        j = v["index"]
        if v["dtype"] != 1 or j <= cut:
            continue
        tokens = v["cat"][v["cls_tok"], 17]
        hit = np.isin(tokens, list(ids)) & np.isin(v["cls_kind"], [1, 2])
        if hit.any():
            if (
                np.flatnonzero(hit).tolist() != [prior["candidate"]]
                or v["a"] != prior["played"]
            ):
                raise ValueError("wrong state")
            return r["opening"], g["trace54"][:j], prior, tokens, v["cls_kind"]
    raise ValueError("no root")


def check(p, key, src, switch=False, repeats=None):
    opening, cut, prior, tokens, kinds = src
    cfg = ARMS[key]
    j = len(cut)
    c, e = setup(
        folder(cfg),
        "Silent",
        opening,
        634000,
        cfg.horizon if not switch else ("two" if cfg.horizon == "one" else "one"),
    )
    if repeats is not None:
        cfg51 = e["SPIRE_BLIND51"].split(",")
        cfg51[1] = str(repeats)
        e["SPIRE_BLIND51"] = ",".join(cfg51)
    c[5:7] = ["sweep", p, str(j)]
    e.update(
        SPIRE_PREFIX62=encode(cut),
        SPIRE_TRAIL54="1",
        SPIRE_FORK53="1",
        SPIRE_REPS53=str(N + 1),
    )
    g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    v = next(x for x in decode(p) if x["index"] == j)
    np.testing.assert_array_equal(v["cls_kind"], kinds)
    np.testing.assert_array_equal(v["cat"][v["cls_tok"], 17], tokens)
    _, fight, turn, _, act, table, _, _ = next(x for x in g["probes51"] if x[0] == j)
    m = len(tokens)
    if (
        g["trace54"][:j] != cut
        or g["restart62"] != j
        or (turn, act) != (prior["turn"], prior["act"])
        or [x["fork"] for x in arms]
        != [[j, act, u, i, m] for u in range(N + 1) for i in range(m)]
        or any(g[t] != arms[v["a"]][t] for t in ("bosses", "deck", "floor", "won"))
        or any(
            x["retry"] or x["practice"] or ("cap" in x and x["cap"][0] != "turns")
            for x in [g, *arms]
        )
    ):
        raise ValueError("mismatched arms")
    z = v["logits"]
    q = offset(table)
    values = np.array([result(x, fight) for x in arms[m:]]).reshape(N, m, 5)
    actions = []
    for i in range(m):
        mask = np.arange(m) == i
        logs = [events_after(x["bosses"][str(fight)], CARD) for x in arms[m + i :: m]]
        if i == prior["candidate"] and None in logs:
            raise ValueError("missing play")
        actions.append(
            {
                "neural": score(z - q, mask)[0],
                "joint": score(z, mask)[0],
                "penalty": float(q[i]),
                "cleared": int(values[:, i, 0].sum()),
                "wins": int(values[:, i, 2].sum()),
                "joy": float(values[:, i, 3].mean()),
                "caps": sum("cap" in a for a in arms[m + i :: m]),
                "plays": sum(x is not None for x in logs),
                "marks": sum(x["proven_mark"] for x in logs if x is not None),
            }
        )
    delta = values[:, prior["candidate"], 0] - values[:, prior["played"], 0]
    print(key, actions[prior["candidate"]], flush=True)
    return {
        "model": digest(folder(cfg) / "scratch.pt"),
        "actions": actions,
        "gain": int((delta > 0).sum()),
        "loss": int((delta < 0).sum()),
    }


def main():
    with TemporaryDirectory() as temp, ThreadPoolExecutor(4) as pool:
        p = Path(temp) / "snapshot"
        src = root(p)
        prior = src[2]
        keys = ("base", "win2", "short", "full", "wide", "long")
        jobs = {k: pool.submit(check, Path(temp) / k, k, src) for k in keys}
        switched = {
            k: pool.submit(check, Path(temp) / (k + "-swap"), k, src, True)
            for k in ("short", "full")
        }
        # Unmatched costs are deliberate here. Hold depth or width fixed in turn.
        controls = {
            (k, depth): pool.submit(
                check,
                Path(temp) / (k + depth),
                k,
                src,
                ARMS[k].horizon != depth,
                2 if depth == "one" else 4,
            )
            for k in ("short", "full")
            for depth in ("one", "two")
        }
        d = {
            "two_by_one": {k: controls[k, "one"].result() for k in switched},
            "four_by_two": {k: controls[k, "two"].result() for k in switched},
            "swapped": {k: job.result() for k, job in switched.items()},
            "code": digest(Path(__file__)),
            "reference": digest(Path("results/graph62-followup.json")),
            "candidate": prior["candidate"],
            "played": prior["played"],
            "reps": N,
            "cut": len(src[1]),
            "arms": {k: jobs[k].result() for k in keys},
        }
    Path("results/graph63-followup.json").write_text(encode(d) + "\n")


if __name__ == "__main__":
    main()
