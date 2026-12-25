"""Held-out menu intervention, preserving the actual policy stream on the factual arm."""

import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g30_build import BUILD, TARGET
from g32_probe import CHECK, PRE, episode
from v8_collect import digest

BIN = BUILD / "target/release/examples/counter32"


def build():
    src = TARGET.read_text()
    for a, b in (
        ("struct Root {", "struct Root { rng:u64, removals:usize,"),
        (
            "d.act,\n                                Root {",
            "d.act,\n                                Root { rng:path.rng, removals,",
        ),
        (
            "let stream = next(&mut streams);",
            "let stream=if rep==0 {r.rng} else {next(&mut streams)};",
        ),
        (
            'end["fork"] =',
            'end["removals"]=json!(r.removals+end["removals"].as_u64().unwrap() as usize);end["fork"] =',
        ),
    ):
        if src.count(a) != 1:
            raise ValueError(a)
        src = src.replace(a, b)
    path = TARGET.with_name("counter32.rs")
    path.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "counter32",
            "--locked",
            "--release",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def forced(h, s, idx, actor=PRE):
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(actor / "edges.json"),
    )
    env.pop("SPIRE_COMBAT_PANEL", None)
    with open(os.devnull, "wb") as sink:
        buf = subprocess.check_output(
            [
                BIN,
                actor / "build.e2ew",
                actor / "combat.e2ew",
                h,
                str(s),
                "sweep",
                sink.name,
                str(idx),
            ],
            env=env,
            timeout=120,
        )
    actual, *forks = map(json.loads, buf.splitlines())
    (menu,) = [x for x in actual["picks"] if x[-1] == idx]
    options = menu[2]
    if [x["fork"] for x in forks] != [
        [idx, menu[0], 0, i, len(options)] for i in range(len(options))
    ]:
        raise ValueError("incomplete intervention")
    original = forks[menu[3]]
    if any(
        original[k] != actual[k] for k in ("bosses", "deck", "won", "floor", "removals")
    ):
        raise ValueError(
            (
                h,
                s,
                idx,
                [
                    k
                    for k in ("bosses", "deck", "won", "floor", "removals")
                    if original[k] != actual[k]
                ],
                original["removals"],
                actual["removals"],
            )
        )
    rest = [x[:4] for x in actual["picks"] if x[-1] > idx]
    if [x[:4] for x in original["picks"]] != rest:
        raise ValueError("changed reward continuation")
    return actual, forks


def earlier(game):
    k, b = max(game["bosses"].items(), key=lambda item: int(item[0]))
    if b["cleared"] or b["room"] not in ("elite", "boss"):
        return None
    menus = [
        menu[-1]
        for menu, n in zip(game["picks"], game["completed"], strict=True)
        if len(menu[2]) > 1 and n < len(game["bosses"])
    ]
    return (k, b, menus)


def check(job):
    h, s = job
    g = episode(PRE, h, s)
    out = {"boss": Counter(), "elite": Counter()}
    target = earlier(g)
    if target is None:
        return out
    k, b, menus = target
    stat = out[b["room"]]
    stat.update(failed=1)
    if not menus:
        return out
    tactical = any(t[2] for t in g["practice"][k][2:])
    stat.update(tested=1, combat=int(tactical))
    hits = []
    done = {}
    for tag, index in (("first", menus[0]), ("last", menus[-1])):
        if index not in done:
            actual, forks = forced(h, s, index)
            if actual["bosses"] != g["bosses"] or actual["picks"] != g["picks"]:
                raise ValueError("prefix mismatch")
            same = [
                x["bosses"][k]
                for x in forks
                if k in x["bosses"]
                and all(
                    x["bosses"][k][key] == b[key] for key in ("act", "room", "boss")
                )
            ]
            done[index] = int(any(x["cleared"] for x in same))
            stat.update(
                menus=1,
                options=len(forks),
                matched=len(same),
                changed=len(forks) - len(same),
                succeeded=sum(x["cleared"] for x in same),
            )
        stat[tag] += done[index]
        hits.append(done[index])
    success = any(hits)
    stat.update(
        draft=int(success),
        both=int(success and tactical),
        only_draft=int(success and not tactical),
        only_combat=int(tactical and not success),
        neither=int(not success and not tactical),
    )
    return out


def main(workers):
    result = {"model": identity(PRE), "binary": digest(BIN)}
    with ThreadPoolExecutor(workers) as pool:
        for h in HEROES:
            stats = {"boss": Counter(), "elite": Counter()}
            for row in pool.map(check, [(h, s) for s in CHECK]):
                for k, entry in stats.items():
                    entry.update(row[k])
            print(h, stats, flush=True)
            result[h] = stats
    Path("results/graph32-counter.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        main(int(sys.argv[1]))
