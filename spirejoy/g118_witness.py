"""Audit rare training victories on additional streams, never in the primary panel."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g55_bank import offset
from g112_entries import tune
from g117_play import settings
from g118_bank import BASE, FIELDS, REPS, rows, score
from v8_collect import digest

EXTRA = 32
OUTPUT = Path("results/graph118-witness.json")


def witness(r):
    h, s, j = r["hero"], r["opening"], r["index"]
    c, e = settings("parent", h, s, False)
    e.update(
        SPIRE_TRAIL54="1",
        SPIRE_STREAM="118010000",
        SPIRE_FORK53="10",
        SPIRE_REPS53=str(REPS + EXTRA + 1),
    )
    tune(e, "saving")
    with TemporaryDirectory() as d:
        c[5:7] = ["sweep", Path(d) / "data", str(j)]
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    n = r["n_classes"]
    ix = offset(g, j, False)
    if (
        [v["fork"] for v in arms]
        != [[j, 1, u, a, n] for u in range(REPS + EXTRA + 1) for a in range(n)]
        or any(
            x["retry"] or x["practice"] or x["restart62"] or "cap" in x for x in arms
        )
        or any(
            x["bosses"][str(i)] != g["bosses"][str(i)] for i in range(ix) for x in arms
        )
        or arms[r["a"]]["bosses"] != g["bosses"]
    ):
        raise ValueError("mismatched training fork")
    values = np.array([score(v, ix, 1, j) for v in arms[n:]]).reshape(
        -1, n, len(FIELDS)
    )
    if not np.allclose(r["results"], values[:REPS], rtol=0, atol=1e-10):
        raise ValueError("non-reproducible training win")
    offers = next(o for _, _, o, _, at in g["picks"] if at == j)
    tags = [name(vocab()[v][1]) if k == 17 else str(k) for k, v in offers]
    wins = []
    for i, v in enumerate(arms[n:]):
        if not v["won"]:
            continue
        win = values[i // n, i % n]
        wins.append(
            {
                "rep": i // n + 1,
                "action": tags[i % n],
                "size": len(v["deck"]),
                "joy": float(win[FIELDS.index("J")]),
                "floor": v["floor"],
                "fights": len(v["bosses"]),
                "recheck": i // n >= REPS,
            }
        )
    return {
        "hero": h,
        "opening": s,
        "floor": r["floor118"],
        "decisions": tags,
        "factual": tags[r["a"]],
        "wins": wins,
        "added_trials": n * EXTRA,
        "added_mean": values[REPS:].mean(0).tolist(),
        "original": values[:REPS].mean(0).tolist(),
    }


def main():
    findings = [
        witness(r)
        for r in rows("train")
        if r["act118"] == 1 and r["results"][:, :, FIELDS.index("won")].any()
    ]
    out = {
        "scope": "Training only. Selected for a witnessed full win after an Act 1 fork.",
        "source": digest(Path(__file__)),
        "fields": list(FIELDS),
        "data": digest(BASE / "train" / "complete.json"),
        "extra": EXTRA,
        "findings": findings,
    }
    OUTPUT.write_text(encode(out) + "\n")
    for q in findings:
        print(q["hero"], q["opening"], q["decisions"], q["wins"], flush=True)


if __name__ == "__main__":
    main()
