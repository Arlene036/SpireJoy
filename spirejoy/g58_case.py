"""Post-evaluation only. Separate planner and policy mass at first legal opportunities."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g53_screen import execute
from g54_usage import REPORT
from g56_case import mass
from g56_policy import offset
from g58_eval import file, read, settings
from v8_collect import digest
from v9_data import decode


def inspect(job, *, configure=settings):
    key, h, r, cards = job
    cmd, env = configure(key, h, r["opening"], False)
    out = {name: Counter(games=1) for name in cards}
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "trace"
        cmd[5:7] = ["trace-cal", p]
        g = json.loads(execute(cmd, env).stdout)
        if any(g[k] != r[k] for k in ("floor", "won", "picks")):
            raise ValueError("different playthrough")
        probes = {v[0]: v for v in g["probes51"]}
        start = {
            name: min(
                i
                for _, _, opts, a, i in g["picks"]
                if opts[a][0] == 17 and opts[a][1] in ids
            )
            for name, ids in cards.items()
        }
        for row in decode(p):
            j = row["index"]
            if row["dtype"] != 1 or j not in probes:
                continue
            for name, ids in cards.items():
                if j <= start[name]:
                    continue
                m = np.isin(row["cat"][row["cls_tok"], 17], ids) & np.isin(
                    row["cls_kind"], [1, 2]
                )
                if not m.any():
                    continue
                b = offset(probes[j][5])
                z = row["logits"].astype(float)
                y = out[name]
                raw = mass(z - b, m)
                both = mass(z, m)
                played = int(m[row["a"]])
                if not y["n"]:
                    y.update(
                        first=1, raw_first=raw, both_first=both, played_first=played
                    )
                y.update(n=1, raw=raw, both=both, played=played)
    return out


def support_examples(rs, vocab):
    sources = set(
        json.loads(Path("knowledge/graph.json").read_text())["roles"]["discard"]
    )
    out = []
    for r in rs:
        acquired = False
        history = []
        for (act, f, offer, a, j), (i, cards, *_) in zip(
            r["picks"], r["context57"], strict=True
        ):
            if i != j:
                raise ValueError("wrong context")
            k, cid = offer[a]
            name = vocab[cid][1].removesuffix("_CARD") if k == 17 else "skip"
            acquired |= name == "MASTER_PLANNER"
            if acquired:
                history.append(
                    {
                        "act": act,
                        "floor": f,
                        "slots": len(cards),
                        "discard": [
                            x for x in cards if x.removesuffix("_CARD") in sources
                        ],
                        "action": name,
                    }
                )
        if history:
            out.append({"floor_reached": r["floor"], "menus": history})
    return out


def run(n):
    vocab = load_vocab()
    ids = {
        k: [
            i
            for i, (t, v) in vocab.items()
            if t == "card" and v.removesuffix("_CARD") == k
        ]
        for k in REPORT
    }
    result = {}
    with ProcessPoolExecutor(n) as pool:
        for key in ("full", "private", "course", "flat", "rank", "shared"):
            result[key] = {"source": digest(file(key))}
            for h, rs in read(key).items():
                if h == "Silent":
                    result[key]["examples"] = support_examples(rs, vocab)
                tasks = []
                for r in rs:
                    subset = {
                        name: v
                        for name, v in ids.items()
                        if "picked" in r["usage"].get(name, [])
                    }
                    if subset:
                        tasks.append((key, h, r, subset))
                agg = {name: Counter() for name in ids}
                for d in pool.map(inspect, tasks):
                    for name, c in d.items():
                        agg[name].update(c)
                result[key][h] = agg
                print(key, h, len(tasks), flush=True)
    Path("results/graph58-case.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
