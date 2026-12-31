"""After evaluation, test playing a card now vs deferring it once.

Never consumed by policies, training samplers, curriculum selection, or rewards.
Use the first multi-option play after pickup. Keep every legal action, including
all targets. Preserve relative action probabilities within each of the two arms.
"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g55_bank import offset
from g65_panel import paired
from g81_settlement import observe
from g91_receipts import prob
from g112_opportunities import QUESTIONS
from g114_receipts import sequences
from g116_play import BASE, CELLS, file, read, settings, stamp
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_data import decode

N = 6
FIELDS = ("clear", "fight_j", "played", "signal", "discard_link", "third", "won")
RESULT = Path("results/graph116-activation.json")


def conditional(z, hit):
    if not hit.any() or hit.all():
        raise ValueError("no contrast")
    weights = np.zeros((2, len(z)))
    for i, m in enumerate((hit, ~hit)):
        weights[i, m] = prob(z[m])
    return weights


def first(g, path, keys):
    acquired = {}
    for _, _, offers, a, j in g["picks"]:
        kind, tok = offers[a]
        if kind == 17 and tok in keys:
            acquired.setdefault(keys[tok], j)
    for r in decode(path):
        if r["dtype"] != 1 or r["n_classes"] < 2:
            continue
        ids = r["cat"][r["cls_tok"], 17]
        cards = np.asarray([keys.get(int(t), "") for t in ids])
        for t, j in list(acquired.items()):
            if r["index"] <= j:
                continue
            hit = (cards == t) & np.isin(r["cls_kind"], (1, 2))
            if hit.any():
                del acquired[t]
                yield t, r, hit


def outcomes(g, idx, card):
    bs = g["bosses"]
    b = bs[str(idx)]
    o = observe(b).get(card, Counter())
    return [
        int(b["cleared"]),
        scalar(credit(b, limit=window(b, True))[0]),
        int(o["played"] > 0),
        int(o["marked"] + o["generated"] + o["ticks"] + o["linked_ticks"] > 0),
        int(sequences(b)["auto_to_hit"] > 0),
        int(
            g["won"]
            or all(bs.get(str(i), {}).get("cleared") for i in range(idx, idx + 3))
        ),
        int(g["won"]),
    ]


def contrast(g, k, s, card, r, hit, tmp):
    j, n = int(r["index"]), int(r["n_classes"])
    idx = offset(g, j, True)
    out = {
        "opening": s,
        "card": card,
        "index": j,
        "legal_count": n,
        "played": int(hit[r["a"]]),
        "mass": float(prob(r["logits"])[hit].sum()),
    }
    if hit.all():
        return dict(out, status="forced")
    c, e = settings(k, "Silent", s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_FORK53="1", SPIRE_REPS53=str(N + 1))
    c[5:7] = ["sweep", tmp, str(j)]
    base, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    act = g["bosses"][str(idx)]["act"]
    if (
        base["trace54"] != g["trace54"]
        or base["bosses"] != g["bosses"]
        or [a["fork"] for a in arms]
        != [[j, act, u, i, n] for u in range(N + 1) for i in range(n)]
        or arms[r["a"]]["bosses"] != g["bosses"]
        or any(a["retry"] or a["practice"] or a["restart62"] for a in arms)
        or any(
            a["bosses"].get(str(i)) != g["bosses"][str(i)]
            for a in arms
            for i in range(idx)
        )
    ):
        raise ValueError("invalid intervention")
    if any("cap" in a for a in arms):
        return dict(out, status="cap")
    y = np.array([outcomes(a, idx, card) for a in arms[n:]]).reshape(N, n, len(FIELDS))
    expected = conditional(r["logits"], hit) @ y.mean(0)
    return dict(out, status="ok", expectation=expected.tolist())


def run(job):
    k, s, picks, keys, source = job
    path = BASE / "activation-v1" / f"{k}-{s}.json"
    if not path.exists():
        c, e = settings(k, "Silent", s, False)
        e["SPIRE_TRAIL54"] = "1"
        with TemporaryDirectory() as tmp:
            trace = Path(tmp) / "cal"
            c[5:7] = ["trace-cal", trace]
            g = json.loads(execute(c, e).stdout)
            if g["picks"] != picks or g["practice"] or g["retry"] or g["restart62"]:
                raise ValueError("unstable factual replay")
            answers = [
                contrast(g, k, s, t, r, hit, Path(tmp) / t)
                for t, r, hit in first(g, trace, keys)
            ]
        path.write_text(encode([source, answers]) + "\n")
    signature, rows = json.loads(path.read_text())
    if signature != source:
        raise ValueError("stale intervention cache")
    return rows


def summarize(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    out = {
        "eligible": len(rows),
        "used": len(valid),
        "arms": N * sum(r["legal_count"] for r in valid),
    }
    if valid:
        v = np.array([r["expectation"] for r in valid])
        out.update(
            now=v[:, 0].mean(0).tolist(),
            defer=v[:, 1].mean(0).tolist(),
            difference={
                t: paired(v[:, 0, i] - v[:, 1, i]) for i, t in enumerate(FIELDS)
            },
        )
    return out


def main(n, keys):
    (BASE / "activation-v1").mkdir(exist_ok=True)
    lookup = {
        i: name(v)
        for i, (kind, v) in vocab().items()
        if kind == "card" and name(v) in QUESTIONS
    }
    actors = {}
    with ProcessPoolExecutor(n) as pool:
        for k in keys:
            signature = {
                "data": digest(file(k)),
                "code": digest(Path(__file__)),
                "weights": stamp(k)["source"],
            }
            jobs = [
                (k, r["opening"], r["picks"], lookup, signature)
                for r in read(k)["Silent"]
                if any("picked" in r["usage"].get(t, ()) for t in QUESTIONS)
            ]
            rows = [item for row in pool.map(run, jobs) for item in row]
            summary = {
                t: summarize([r for r in rows if r["card"] == t]) for t in QUESTIONS
            }
            actors[k] = dict(signature, rows=rows, summary=summary)
            print(k, len(jobs), len(rows), flush=True)
    if tuple(keys) == tuple(CELLS):
        RESULT.write_text(
            encode({"actors": actors, "reps": N, "fields": FIELDS}) + "\n"
        )


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:] or CELLS)
