"""Replay all legal options from a matched first difference, continuing with strong."""

import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from g5_evidence import trace
from g6_run import graph
from g7_forks import run_one
from g7_run import legacy
from g7_view import page
from g9_use import evidence, linked
from g10_pairs import first_change
from g11_eval import wait_for
from g14_accel import BIN, REPLAY, RESULT
from g14_collect import OUT, ROLES, TEST, digest, read, weights, write
from g14_run import ARMS
from kg_report import GRAPH, Joy16RewardModel, Pulse, load_vocab, observe_run
from switch_review import display_menu
from v9_data import decode

DEST = OUT / "first"
HEAD = OUT / "strong/relation.json"
N = 24
ACTOR = ARMS["strong"]


def selected(h):
    total = 0
    for s in TEST:
        paths = [OUT / k / f"{h}-{s}.gz" for k in ("strong", "soff")]
        for f in paths:
            wait_for(f)
        a, b = [read(f)[0] for f in paths]
        i = first_change(a, b)
        if i is not None:
            yield h, s, a, i, b["picks"][i][3]
            total += 1
        if total == N:
            break


def tokens(job):
    h, s, g, i, _ = job
    a, b, d = weights(ACTOR)
    file = DEST / f"{h}-{s}.bin"
    live = json.loads(
        subprocess.check_output(
            [BIN, a, b, h, str(s), "panel", file, "--draft", d],
            env=dict(os.environ, SPIRE_RELATION=str(HEAD)),
        )
    )
    if [p[:4] for p in g["picks"]] != [p[:4] for p in live["picks"]]:
        raise ValueError("panel mismatch")
    return list(decode(file))[i]


def main(jobs):
    from v8_model import N as net

    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    DEST.mkdir(exist_ok=True)
    engines = json.loads(RESULT.read_text())
    if engines["sim"] != digest(BIN) or engines["fork"] != digest(REPLAY):
        raise ValueError("wrong engine")
    other = OUT / "soff/relation.json"
    for f in (HEAD, other):
        wait_for(f)
    plan = {
        "panel": TEST,
        "max_first_per_role": N,
        "continuation": "strong",
        "engine": digest(REPLAY),
        "actors": list(map(digest, weights(ACTOR))),
        "on": digest(HEAD),
        "off": digest(other),
    }
    write(DEST / "plan.json", plan)
    replay = partial(run_one, dest=DEST, exe=REPLAY, actor=ACTOR, head=HEAD)
    document = json.loads(GRAPH.read_text())
    label = {x["id"]: x["name"] for x in document["nodes"]}
    catalog = graph()
    judge = Joy16RewardModel()
    vocab = load_vocab()
    rows = []
    totals = {h: Counter() for h in ROLES}

    def names(pairs):
        return sorted(
            {" × ".join(label[v.removesuffix("_CARD")] for v in pair) for pair in pairs}
        )

    with ThreadPoolExecutor(jobs) as pool:
        for h in ROLES:
            c = totals[h]
            pulse = Pulse(h)
            cohort = list(selected(h))
            tasks = [
                (h, s, g, i, k)
                for _, s, g, i, _ in cohort
                for k in range(len(g["picks"][i][2]))
            ]
            list(pool.map(replay, tasks))
            for (_, s, g, i, b), token in zip(
                cohort, pool.map(tokens, cohort), strict=True
            ):
                act, floor, offers, a, _ = g["picks"][i]
                _, held, _, raw, _, z = g["kg"][i]
                deck, relics, titles = display_menu(token, net.C)
                if (
                    a == b
                    or a != np.argmax(z)
                    or b != np.argmax(raw)
                    or token["a"] != a
                    or sum(deck.values()) != len(held)
                ):
                    raise ValueError("mismatched first choice")
                opts = []
                for k, ((kind, vid), title) in enumerate(
                    zip(offers, titles, strict=True)
                ):
                    (x,) = read(DEST / f"{h}-{s}-{k}.gz")
                    if x.get("cap"):
                        raise ValueError("capped")
                    relay = bool(trace(legacy(x))["with_transfer"])
                    x.pop("kg")
                    u = observe_run(
                        x, h, "joy16", judge, pulse, vocab, document["roles"]
                    )
                    key = catalog["targets"].get(str(vid)) if kind == 17 else None
                    links = linked(held, key, catalog["sources"])
                    paid = set()
                    if u["wins"]:
                        for boss in x["bosses"].values():
                            paid.update(evidence(boss)[2])
                    opts.append(
                        {
                            "title": title,
                            "full": z[k],
                            "plain": raw[k],
                            "pairs": names(links),
                            "paid": names(links & paid),
                            "transfer": relay,
                            "win": bool(u["wins"]),
                            "highlight": bool(u["high"]),
                            "R": float(u["reward"]),
                        }
                    )
                c.update(
                    roots=1,
                    options=len(opts),
                    all_win=int(all(o["win"] for o in opts)),
                    alternative_high=int(
                        not opts[a]["highlight"] and any(o["highlight"] for o in opts)
                    ),
                )
                for key, name in [
                    ("win", "wins"),
                    ("highlight", "high"),
                    ("R", "reward"),
                    ("transfer", "transfer"),
                    ("paid", "paid"),
                ]:
                    x, y = (
                        int(bool(opts[k][key])) if key == "paid" else opts[k][key]
                        for k in (a, b)
                    )
                    c.update(
                        {
                            name + "_original": x,
                            name + "_swapped": y,
                            name + "_better": int(x > y),
                            name + "_worse": int(x < y),
                        }
                    )
                rows.append(
                    {
                        "hero": "战士" if h == ROLES[0] else "猎人",
                        "act": act,
                        "floor": floor,
                        "opening": s,
                        "deck": list(deck.items()),
                        "relics": relics,
                        "options": opts,
                        "on": a,
                        "off": b,
                    }
                )
            print(h, c, flush=True)
    write(Path("results/graph14-first.json"), {"plan": plan, "roles": totals})
    base = Path("knowledge/menus.html").read_text().split("</style>")[0]
    template = Path("knowledge/forks14.html").read_text()
    entries = json.dumps(rows, allow_nan=False, ensure_ascii=False).replace(
        "<", r"\u003c"
    )
    (OUT / "forks.html").write_text(base + template.replace("__DATA__", entries))
    wait_for(OUT / "fixed.npz")
    page(OUT, "knowledge/compare14.html", extra=False)


if __name__ == "__main__":
    main(int(sys.argv[1]))
