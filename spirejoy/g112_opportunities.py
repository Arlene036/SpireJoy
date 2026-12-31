"""Post-hoc audit of two user questions. No outputs feed a policy or reward."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __name__ == "__main__":
    from g57_uid import install

    install()

import g91_receipts as replay
from g26_eval import encode
from g29_usage import name, vocab
from g112_play import CELLS, file, read, settings
from v8_collect import digest
from v9_data import decode

QUESTIONS = ("MASTER_PLANNER", "CORROSIVE_WAVE")
RESULT = Path("results/graph112-opportunities.json")


GRAPH = Path("knowledge/graph.json")


def first_opportunity(path, indices, keys):
    out = {}
    for r in decode(path):
        if r["dtype"] != 1 or r["n_classes"] < 2:
            continue
        ids = r["cat"][r["cls_tok"], 17]
        cards = [keys.get(int(t), "") for t in ids]
        for t in indices:
            if t in out or r["index"] <= indices[t]:
                continue
            hits = (np.asarray(cards) == t) & np.isin(r["cls_kind"], (1, 2))
            if not hits.any():
                continue
            i = r["a"]
            a = int(ids[i])
            choice = (
                name(vocab()[a][1])
                if r["cls_kind"][i] in (1, 2)
                and a in vocab()
                and vocab()[a][0] == "card"
                else "NON_CARD"
            )
            out[t] = (int(hits[i]), choice)
    return out


def support(game, keys, groups):
    found = {}
    for (_, _, options, pick, j), (at, deck, *_) in zip(
        game["picks"], game["context57"], strict=True
    ):
        if j != at:
            raise ValueError("unmatched context")
        kind, token = options[pick]
        if kind == 17 and token in keys:
            q = keys[token]
            found.setdefault(q, sum(name(x) in groups[q] for x in deck))
    return found


def report():
    keys = {
        i: name(v)
        for i, (kind, v) in vocab().items()
        if kind == "card" and name(v) in QUESTIONS
    }
    out = {
        "source": digest(Path(__file__)),
        "reader": digest(Path("g91_receipts.py")),
        "actors": {},
    }
    out["graph"] = digest(GRAPH)
    groups = {
        x["id"]: set(x["groups"][0]["targets"])
        for x in json.loads(GRAPH.read_text())["nodes"]
        if x["id"] in QUESTIONS
    }
    original = replay.choices
    for k in CELLS:
        alternatives = {q: Counter() for q in QUESTIONS}
        density = {q: {str(j): Counter() for j in range(3)} for q in QUESTIONS}
        first = {}

        def tracked(g, p, indices, keys, store=first):
            store.update(first_opportunity(p, indices, keys))
            return original(g, p, indices, keys)

        counts = {q: Counter() for q in QUESTIONS}
        for game in read(k)["Silent"]:
            obs = game["usage"]
            picked = {q for q in QUESTIONS if "picked" in obs.get(q, ())}
            if not picked:
                continue
            first.clear()
            sizes = support(game, keys, groups)
            with patch.multiple(replay, settings=settings, choices=tracked):
                _, checks, _, _ = replay.one((k, game, keys))
            if picked != checks.keys():
                raise ValueError("missing acquired card")
            for q, d in checks.items():
                available = d["menus"] > 0
                if available != (q in first):
                    raise ValueError("inconsistent opportunities")
                drawn = "draw" in obs[q]
                density[q][str(min(2, sizes[q]))].update(
                    runs=1, playable=int(available), played=d["used"]
                )
                if available and not d["used"]:
                    alternatives[q][first[q][1]] += 1
                counts[q].update(
                    first_play=first[q][0] if available else 0,
                    runs=1,
                    drawn=int(drawn),
                    playable=int(available),
                    played=d["used"],
                    later=d["later"],
                    triggered=d["triggered"],
                    after_draw_unused=int(drawn and not d["used"]),
                    playable_unused=int(available and not d["used"]),
                    ever_top_raw=int(d["raw_top"] > 0),
                    ever_top_search=int(d["assisted_top"] > 0),
                )
        out["actors"][k] = {
            "counts": counts,
            "data": digest(file(k)),
            "alternatives": alternatives,
            "support": density,
        }
        print(k, counts, flush=True)
    return out


if __name__ == "__main__":
    RESULT.write_text(encode(report()) + "\n")
