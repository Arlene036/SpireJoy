"""One post-test case. Exclude the four streams used to discover the discrepancy."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g53_screen import execute
from g54_choices import REPS, events_after, result
from g56_policy import offset
from g62_eval import file, read, settings
from g62_search import score
from v8_collect import digest
from v9_data import decode

FRESH = 128
CARD = "MASTER_PLANNER"


def replay(folder):
    ref = Path("results/graph62-choices.json")
    picks = json.loads(ref.read_text())
    if digest(file("full")) != picks["source"] or picks["reps"] != REPS:
        raise ValueError("wrong discovery panel")
    (first,) = [v for name, h, v in picks["rows"] if name == CARD and h == "Silent"]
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
    p = folder / "case.bin"
    c[5:7] = ["trace-cal", p]
    e.update(SPIRE_FORK53="1,2", SPIRE_REPS53=str(FRESH + REPS), SPIRE_TRAIL54="1")
    g = json.loads(execute(c, e).stdout)
    if any(g[t] != r[t] for t in ("picks", "won", "floor")):
        raise ValueError("wrong factual run")
    for v in decode(p):
        j = v["index"]
        if j <= cut or v["dtype"] != 1:
            continue
        tokens = v["cat"][v["cls_tok"], 17]
        hit = np.isin(tokens, list(ids)) & np.isin(v["cls_kind"], [1, 2])
        if hit.any():
            break
    else:
        raise ValueError("no opportunity")
    (a,) = np.flatnonzero(hit).tolist()
    old = int(v["a"])
    _, f, turn, _, act, table, _, _ = next(x for x in g["probes51"] if x[0] == j)
    m = len(hit)
    if a == old or [act, turn, m] != [first["act"], first["turn"], first["actions"]]:
        raise ValueError("wrong decision")
    c[5:7] = ["sweep", p, str(j)]
    raw, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    if (
        raw["trace54"] != g["trace54"]
        or any(arms[old][k] != g[k] for k in ("deck", "bosses", "won", "floor"))
        or [x["fork"] for x in arms]
        != [[j, act, z, u, m] for z in range(FRESH + REPS) for u in range(m)]
        or any(
            x["retry"] or x["practice"] or ("cap" in x and x["cap"][0] != "turns")
            for x in arms
        )
    ):
        raise ValueError("bad matched continuations")
    all_scores = np.asarray([result(x, f) for x in arms]).reshape(-1, m, 5)
    for i, key in [(a, "forced_mean"), (old, "played_mean")]:
        np.testing.assert_allclose(all_scores[:REPS, i].mean(0), first[key])
    values = all_scores[REPS:]
    rows = []
    for u in range(m):
        logs = [
            events_after(x["bosses"][str(f)], CARD) for x in arms[REPS * m + u :: m]
        ]
        if u == a and None in logs:
            raise ValueError("action mismatch")
        z = v["logits"]
        mask = np.arange(m) == u
        q = offset(table)
        vec = values[:, u]
        row = {
            "kind": int(v["cls_kind"][u]),
            "card": vocab[int(tokens[u])][1] if v["cls_kind"][u] in (1, 2) else None,
            "neural": score(z - q, mask)[0],
            "joint": score(z, mask)[0],
            "search_offset": float(q[u]),
            "cleared": int(vec[:, 0].sum()),
            "wins": int(vec[:, 2].sum()),
            "J": float(vec[:, 3].mean()),
            "caps": sum("cap" in x for x in arms[REPS * m + u :: m]),
            "played": sum(x is not None for x in logs),
        }
        for field in ("discard_to_auto", "proven_mark"):
            row[field] = sum(bool(x and x[field]) for x in logs)
        rows.append(row)
    delta = values[:, a, :] - values[:, old, :]
    ix = np.random.default_rng(6201).integers(FRESH, size=(5000, FRESH))
    out = {
        "source": digest(Path(__file__)),
        "reference": digest(ref),
        "act": act,
        "turn": turn,
        "played": old,
        "candidate": a,
        "excluded": REPS,
        "fresh": FRESH,
        "actions": rows,
        "delta": {
            k: [
                float(delta[:, i].mean()),
                *np.quantile(delta[ix, i].mean(axis=1), [0.025, 0.975]).tolist(),
            ]
            for i, k in [(0, "fight"), (3, "J")]
        },
        "gain": int((delta[:, 0] > 0).sum()),
        "loss": int((delta[:, 0] < 0).sum()),
    }
    return out


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        m = replay(Path(root))
    Path("results/graph62-followup.json").write_text(encode(m) + "\n")
    print(m["delta"], m["gain"], m["loss"])
