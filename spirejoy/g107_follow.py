"""Diagnostic only. A second all-option fork at the first observed resource opportunity."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g55_bank import offset as battle_id
from g91_receipts import prob
from g106_eval import read
from g106_play import settings
from g107_setup import (
    EXTRA,
    FIELDS,
    KEY,
    OBSERVER,
    REPS,
    availability,
    outcome,
    roots,
    suppliers,
)
from joyrm.realized import timeline
from joyrm.settled30 import trace, window
from v8_collect import digest
from v9_data import decode
from v9_score import raw

SRC = Path("results/graph107-setup.json")


def branches(r, cut, p):
    c, e = settings("full", r["hero"], r["opening"], False)
    c[0] = OBSERVER
    e.update(
        SPIRE_TRAIL54="1",
        SPIRE_PREFIX62=encode(cut),
        SPIRE_FORK53="1,2",
        SPIRE_REPS53=str(REPS),
    )
    j = len(cut)
    c[5:7] = ["sweep", p, str(j)]
    g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    row = next(decode(p))
    f = battle_id(g, j, True)
    n = row["n_classes"]
    act = g["bosses"][str(f)]["act"]
    if (
        g["trace54"][:j] != cut
        or g["restart62"] != j
        or row["index"] != j
        or row["dtype"] != 1
        or n < 2
        or [a["fork"] for a in arms]
        != [[j, act, b, i, n] for b in range(REPS) for i in range(n)]
        or any("cap" in a for a in arms)
        or any(arms[row["a"]][k] != g[k] for k in ("won", "bosses", "floor", "deck"))
    ):
        raise ValueError("unmatched fork")
    return g, row, f, arms


def witnesses(arms, f, mask):
    """A played card can have an immediate effect with no downstream damage attribution."""
    totals = Counter()
    beneficiaries = Counter()
    defense = Counter()
    for a in arms:
        if not mask[a["fork"][3]]:
            continue
        totals.update(runs=1)
        b = a["bosses"][str(f)]
        _, plays = timeline(b)
        effects = set()
        for src, j, mode in trace(b, limit=window(b, True))[1]:
            if mode != "marked" or name(b["events"][src][1][3][2]) != KEY:
                continue
            beneficiaries[name(b["events"][j][1][3][2])] += 1
            if j not in plays:
                effects.add("missing")
                continue
            node = plays[j]
            for at, grant in node.events["block"]:
                turn, _, bal, _ = b["events"][at][1]
                prior = bal - grant[1]
                later = [e for _, (t, _, _, e) in b["events"][at + 1 :] if t == turn]
                later_in = sum(e[1] for e in later if e[0] == "incoming")
                ledger = raw(b, window(b, True), True)["ledger"]
                attributed = sum(
                    n
                    for i, src, n in ledger
                    if src == j and b["events"][i][1][3][0] == "incoming"
                )
                defense.update(
                    grants=1,
                    gained=grant[1],
                    already_present=prior,
                    same_turn_blocked=later_in,
                    any_blocked=int(later_in > 0),
                    more_than_prior=int(later_in > prior),
                    credited=attributed,
                )
                if attributed:
                    effects.add("used_block")
            effects.update(
                t
                for t in (
                    "hit",
                    "block",
                    "gain",
                    "draw",
                    "power",
                    "burn",
                    "discard",
                    "gen",
                )
                if node.seen(t)
            )
            if any(
                i > j and other.turn == node.turn and not other.auto
                for i, other in plays.items()
            ):
                effects.add("followed")
        totals.update(effects)
    return {"events": totals, "beneficiaries": beneficiaries, "defense": defense}


def inspect(r, idx, p):
    (cut, _, hit), _ = roots(r, idx, p)
    _g, row, f, arms = branches(r, cut, p)
    branch = int(np.flatnonzero(hit).item())
    n = row["n_classes"]
    root_steps = 1
    for a in arms[branch::n]:
        b = a["bosses"][str(f)]
        events = b["events"]
        t = next(
            i for i, (_, _, _, e) in events if e[0] == "play" and name(e[2]) == KEY
        )
        prior = set(b["observed"][t][1])
        draws = {}
        for i, (_, _, _, e) in events:
            if i > t and e[0] == "draw" and e[1] in set(b["observed"][i][1]) - prior:
                draws.setdefault(e[1], i)
        for k, menu in enumerate(b["legal107"][root_steps:]):
            if not availability([menu], draws)[3]:
                continue
            prefix = cut + [[1, branch, n]] + a["trace54"][:k]
            v, x, j, alternatives = branches(r, prefix, p)
            state = v["bosses"][str(j)]
            if (
                j != f
                or state["legal107"][0] != menu
                or state["events"][: menu[0]] != events[: menu[0]]
            ):
                raise ValueError("opportunity changed")
            pos, hand, _, plays = menu
            ready = {u for u in hand if draws.get(u, pos) < pos}
            sel = np.isin(x["cls_kind"], (1, 2))
            allow = np.zeros(x["n_classes"], bool)
            allow[sel] = [
                cid in suppliers() and bool(ready - {uid}) for cid, uid in plays
            ]
            if (
                not allow.any()
                or allow.all()
                or not np.array_equal(
                    x["cat"][x["cls_tok"][sel], 17], [i for i, _ in plays]
                )
            ):
                raise ValueError("action identity")
            y = np.asarray([outcome(q, f) for q in alternatives]).reshape(
                REPS, len(allow), -1
            )
            return {
                "suppliers": [
                    name(vocab()[int(cid)][1])
                    for cid in x["cat"][x["cls_tok"][allow], 17]
                ],
                "play_events": witnesses(alternatives, f, allow),
                "other_events": witnesses(alternatives, f, ~allow),
                "options": len(allow),
                "matching": int(allow.sum()),
                "prior_probability": float(prob(x["logits"])[allow].sum()),
                "play": y[:, allow].mean((0, 1)).tolist(),
                "other": y[:, ~allow].mean((0, 1)).tolist(),
            }
    raise ValueError("no eligible menu")


def main():
    prior = json.loads(SRC.read_text())
    keys = prior["fields"]
    rows = [r for r in read("full")["Silent"] if KEY in r["usage"]]
    ids = [i for i, (kind, t) in vocab().items() if kind == "card" and name(t) == KEY]
    results = []
    with TemporaryDirectory() as d:
        for r, x in zip(rows, prior["samples"], strict=True):
            if x["now"][keys.index("other_outlet_after_redraw")]:
                result = inspect(r, ids, Path(d) / "rows")
                print(result, flush=True)
                results.append(result)
    if len(results) != 2:
        raise ValueError("different cohort")
    Path("results/graph107-follow.json").write_text(
        encode(
            {
                "source": digest(Path(__file__)),
                "prior": digest(SRC),
                "fields": [*FIELDS, *EXTRA],
                "streams": REPS,
                "samples": results,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
