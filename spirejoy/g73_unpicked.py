"""Post-hoc coverage for community-panel cards never sampled in the held main arm.

No new fitting. Compare all actions on new streams and check the original path
separately. A name-level play need not identify a particular acquired instance.
"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g27_graph import COEFS
from g53_screen import execute
from g54_choices import events_after
from g55_bank import FIELDS, offset, pay
from g57_context import GRAPH
from g70_panel import distribution
from g73_eval import file, read, settings
from v8_collect import digest

REPS = 8


def jobs(rs, panel, vocab):
    candidates = []
    picked = set()
    for r in rs:
        for (act, floor, offer, choice, index), (j, current, _, raw, edges, _) in zip(
            r["picks"], r["context57"], strict=True
        ):
            if j != index:
                raise ValueError("invalid context")
            names = [
                vocab[c][1].removesuffix("_CARD") if k == 17 else None for k, c in offer
            ]
            picked.add(names[choice])
            for name in sorted(set(names).intersection(panel)):
                if names.count(name) != 1:
                    raise ValueError("ambiguous candidate")
                candidates.append(
                    (
                        name,
                        r["hero"],
                        r["opening"],
                        index,
                        act,
                        floor,
                        current,
                        offer,
                        choice,
                        names.index(name),
                        raw,
                        edges,
                        r["picks"],
                    )
                )
    return [x for x in candidates if x[0] not in picked]


def run(job):
    name, h, s, index, act, floor, current, offer, choice, target, raw, edges, picks = (
        job
    )
    mask = np.array([k == 17 for k, c in offer])
    bonus = np.array(edges) @ COEFS["strong"]
    probs = [
        float(distribution(np.array(raw), scale * bonus, mask, 0.35)[target])
        for scale in (0, 1, 4)
    ]
    c, e = settings("full", h, s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_FORK53="10", SPIRE_REPS53=str(REPS + 1))
    n = len(offer)
    with TemporaryDirectory() as tmp:
        c[5:7] = ["sweep", Path(tmp) / "fork", str(index)]
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    f = offset(g, index, False)
    if (
        g["picks"] != picks
        or [r["fork"] for r in arms]
        != [[index, act, u, i, n] for u in range(REPS + 1) for i in range(n)]
        or any(
            r["retry"] or r["practice"] or r["restart62"] or "cap" in r
            for r in [g, *arms]
        )
        or any(g[k] != arms[choice][k] for k in ("won", "floor", "deck", "bosses"))
        or any(
            r["bosses"][str(i)] != g["bosses"][str(i)] for i in range(f) for r in arms
        )
    ):
        raise ValueError("unverified fork")
    values = np.asarray([pay(r, f) for r in arms[n:]]).reshape(REPS, n, len(FIELDS))
    roles = json.loads(GRAPH.read_text())["roles"]
    counts = Counter()
    for r in arms[n + target :: n]:
        events = [
            events_after(r["bosses"][str(i)], name) for i in range(f, len(r["bosses"]))
        ]
        counts["played"] += int(any(x is not None for x in events))
        counts.update(
            {
                k: int(any(x and x[k] > 0 for x in events))
                for k in ("discard_events", "discard_to_auto", "proven_mark")
            }
        )
    return {
        "hero": h,
        "opening": s,
        "card": name,
        "floor": floor,
        "index": index,
        "n_cards": len(current),
        "already_owned": sum(t.removesuffix("_CARD") == name for t in current),
        "supply": {
            k: sum(t.removesuffix("_CARD") in roles[k] for t in current)
            for k in ("discard", "draw")
        },
        "probabilities": probs,
        "options": n,
        "actual": choice,
        "candidate": target,
        "mean": values.mean(0).tolist(),
        "events": counts,
    }


def main(workers):
    panel = Path("results/graph15.json")
    listed = json.loads(panel.read_text())["community"]
    vocab = load_vocab()
    tasks = [
        job for h, rs in read("full").items() for job in jobs(rs, listed[h], vocab)
    ]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(run, tasks))
    output = {
        "source": digest(Path(__file__)),
        "actor_records": digest(file("full")),
        "panel": digest(panel),
        "graph": digest(GRAPH),
        "streams": REPS,
        "fields": FIELDS,
        "rows": rows,
    }
    Path("results/graph73-unpicked.json").write_text(encode(output) + "\n")
    print(len(rows), sum(r["options"] for r in rows) * REPS)


if __name__ == "__main__":
    main(int(sys.argv[1]))
