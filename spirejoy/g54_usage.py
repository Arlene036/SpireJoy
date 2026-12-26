"""Post-evaluation only. Did the player have a legal way to play a monitored card?"""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g54_eval import execute, file, read, settings
from v9_collect import digest
from v9_data import decode

# Report filters only. No trainer imports this module.
REPORT = (
    "MASTER_PLANNER",
    "CORROSIVE_WAVE",
    "GRAND_FINALE",
    "JUGGLING",
    "THRASH",
    "STOKE",
)


def inspect(k, h, r, names, *, configure=settings, sampled=False):
    with TemporaryDirectory() as folder:
        cmd, env = configure(k, h, r["opening"], audit=False)
        p = Path(folder) / "replay.bin"
        cmd[5:7] = ["trace-cal", p]
        g = json.loads(execute(cmd, env).stdout)
        if any(g[t] != r[t] for t in ("picks", "won", "floor")):
            raise ValueError("changed run")
        probes = {v[0]: v for v in g["probes51"]}
        cards = {
            n: min(
                i
                for _, _, opts, a, i in g["picks"]
                if opts[a][0] == 17 and opts[a][1] in ids
            )
            for n, ids in names.items()
        }
        out = {n: Counter() for n in names}
        turns = {n: set() for n in names}
        for v in decode(p):
            if v["dtype"] != 1:
                continue
            idx = v["index"]
            ids = v["cat"][v["cls_tok"], 17]
            for n, start in cards.items():
                if idx <= start:
                    continue
                hit = np.isin(ids, names[n]) & np.isin(v["cls_kind"], [1, 2])
                if not hit.any():
                    continue
                y = out[n]
                y["legal"] += 1
                y["played"] += int(hit[v["a"]])
                y["policy_best"] += int(hit[v["logits"].argmax()])
                if idx in probes:
                    _, fight, turn, _, _, table, _, decision = probes[idx]
                    if (decision is None) != sampled or (
                        not sampled and v["a"] != decision
                    ):
                        raise ValueError("decision mismatch")
                    turns[n].add((fight, turn))
                    q = np.asarray(table).sum(0)
                    y["searches"] += 1
                    y["search_best_including_ties"] += int(q[hit].max() == q.max())
                    y["search_strict_best"] += (
                        int(q[hit].max() > q[~hit].max()) if not hit.all() else 0
                    )
        for name, c in out.items():
            c.update(
                games=1,
                had_choice=int(c["legal"] > 0),
                played_games=int(c["played"] > 0),
                search_turns=len(turns[name]),
            )
        return out


def main():
    vocab = load_vocab()
    ids = {
        n: [
            i
            for i, (t, v) in vocab.items()
            if t == "card" and v.removesuffix("_CARD") == n
        ]
        for n in REPORT
    }
    result = {}
    for key in ("team", "dual", "joint", "full"):
        tally = {n: Counter() for n in ids}
        for h, rows in read(key).items():
            for r in rows:
                names = {
                    n: v for n, v in ids.items() if "picked" in r["usage"].get(n, [])
                }
                if names:
                    for n, x in inspect(key, h, r, names).items():
                        tally[n].update(x)
        result[key] = {"records": digest(file(key)), "counts": tally}
        print(key, tally, flush=True)
    Path("results/graph54-usage.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
