"""Post-test draft-only temperature sensitivity. No updates or model selection."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from g57_uid import install

if __name__ in ("__main__", "__mp_main__"):
    install()

import numpy as np

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g57_context import GRAPH, SUPPORT, soft
from g67_eval import replay
from g68_eval import file, read
from g68_play import ARMS, BASE, TEST, settings, stamp
from g68_support import measure, totals
from g68_transfer import FIELDS, difference
from v8_collect import digest

TEMPS = (0.35, 1.0, 1.5)
KEYS = (*FIELDS, "hero", "opening", "trace54", "picks", "context57")


def configure(key, h, s):
    arm, t = key.split("-")
    cmd, env = settings(arm, h, s)
    if (
        tuple(map(float, env["SPIRE_FAMILIES60"].split(","))) != (1, 1, 1)
        or float(t) not in TEMPS
    ):
        raise ValueError("unexpected reference")
    env["SPIRE_FAMILIES60"] = f"1,{t},1"
    return cmd, env


def one(job):
    r = replay(job, configure, ARMS)
    return {k: r[k] for k in KEYS}


def summarize(runs, t, roles, vocab):
    chosen = []
    expected = []
    skips = 0
    for r in runs:
        for (_, _, cards, index, i), (j, _, _, _, _, scores) in zip(
            r["picks"], r["context57"], strict=True
        ):
            if i != j or len(cards) != len(scores):
                raise ValueError("wrong menu")
            # This field is logged before application of the family temperature.
            p = soft(np.array(scores) / t)
            chosen.append(int(index == p.argmax()))
            expected.append(float(p.max()))
            skips += int(cards[index][0] == 18)
    return {
        "menus": len(chosen),
        "top": mean(chosen),
        "expected_top": mean(expected),
        "skip": skips,
        "support": totals(
            [item for r in runs for item in measure(r, vocab, roles, SUPPORT, t)]
        ),
        **{k: sum(x[k] for x in runs) for k in ("won", "high", "act1", "act2", "cap")},
        "joy": mean(r["complete_j"] for r in runs),
    }


def main(n):
    ref = read("full")
    data = {1.0: ref}
    meta = {
        "source": digest(Path(__file__)),
        "full": stamp("full"),
        "input": digest(file("full")),
        "support": digest(Path("g68_support.py")),
        "graph": digest(GRAPH),
    }
    out = {"source": meta, "results": {}, "files": {}}
    with ProcessPoolExecutor(n) as pool:
        for h in HEROES:
            for r in ref[h][:3]:
                probe = pool.submit(one, ("full-1.0", h, r["opening"])).result()
                if any(r[k] != v for k, v in probe.items()):
                    raise ValueError("control replay mismatch")
        for t in TEMPS:
            if t == 1.0:
                continue
            f = BASE / f"draft-temp-{t}.jsonl"
            jobs = [(f"full-{t}", h, s) for s in TEST for h in HEROES]
            head = encode(dict(meta, temperature=t))
            if not f.exists():
                f.write_text(head + "\n")
            with f.open() as fp:
                if next(fp).strip() != head:
                    raise ValueError("settings changed")
                rows = list(map(json.loads, fp))
            with f.open("a") as fp:
                for row in pool.map(one, jobs[len(rows) :]):
                    print(encode(row), file=fp, flush=True)
                    rows.append(row)
            if [(f"full-{t}", r["hero"], r["opening"]) for r in rows] != jobs:
                raise ValueError("wrong pairing")
            data[t] = {h: [r for r in rows if r["hero"] == h] for h in HEROES}
            out["files"][str(t)] = digest(f)
            print(t, [sum(x["act1"] for x in data[t][h]) for h in HEROES], flush=True)
    roles = json.loads(GRAPH.read_text())["roles"]
    vocab = load_vocab()
    for h in HEROES:
        out["results"][h] = {
            str(t): dict(
                summarize(data[t][h], t, roles, vocab),
                delta=difference(data[t][h], ref[h]),
            )
            for t in TEMPS
        }
    Path("results/graph68-temp.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
