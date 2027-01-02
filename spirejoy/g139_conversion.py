"""Delayed payment in natural runs, plus paired activation cases after the test."""

import json
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g138_play as earlier
import g138_startup as old
import g139_play as play
import g139_startup as new
from g26_eval import HEROES, encode
from joyrm.conversion139 import observe
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest


def collect(job):
    k, h, s, sha = job
    p = play.path(k, h, s)
    if digest(p) != sha:
        raise ValueError("changed game")
    g = json.loads(zlib.decompress(p.read_bytes()))
    c = Counter()
    for b in g["bosses"].values():
        c["fights"] += 1
        if not any(e[3][0] == "flash" for _, e in b["events"]):
            continue
        r = observe(b)
        if r["triggers"]:
            c.update(r)
            c["trigger_battles"] += 1
            c["extra_battles"] += int(r["indirect_only"] > 0)
            c["new_battles"] += int(r["immediate"] == 0 and r["converted"] > 0)
            c["high"] += int(scalar(credit(b, limit=window(b, True))[0]) >= 1 - 1e-7)
    c["runs"] = 1
    c["any_conversion"] = int(c["converted"] > 0)
    return c


def intervene(job):
    variant, k, row = job
    module = old if variant == 138 else new
    original = module.probe.observe

    def wrap(b):
        return original(b) | observe(b)

    with patch.object(module.probe, "observe", wrap):
        result = module.one((k, row))
    if result:
        return {
            "version": variant,
            "actor": k,
            "opening": row["opening"],
            "stats": result,
        }


def main(workers):
    out = {"counts": {}}
    menus = []
    src = [
        "joyrm/conversion139.py",
        "joyrm/settled30.py",
        "v9_score.py",
        "g139_conversion.py",
        "g129_startup.py",
        "g139_startup.py",
        "g138_startup.py",
        earlier.BIN,
        play.BIN,
        earlier.file("joint"),
    ]
    archive = earlier.read("joint")["Silent"]
    menus.extend((138, "joint", r) for r in archive if r["opening"] == 333100162)
    if len(menus) != 1:
        raise ValueError("missing diagnostic")
    with ProcessPoolExecutor(workers) as pool:
        for key in ("joint", "guard", "local", "context", "bridge"):
            src.append(play.file(key))
            episodes = play.read(key)
            out["counts"][key] = {}
            for h in HEROES:
                group = Counter()
                jobs = [(key, h, r["opening"], r["event_hash"]) for r in episodes[h]]
                for c in pool.map(collect, jobs, chunksize=16):
                    group.update(c)
                out["counts"][key][h] = group
                print(key, h, group, flush=True)
            menus.extend(
                (139, key, r)
                for r in episodes["Silent"]
                if new.probe.CARD in r["usage"]
            )
        out["first_use"] = list(filter(None, pool.map(intervene, menus)))
    out["source"] = {str(p): digest(Path(p)) for p in src}
    Path("results/graph139-conversion.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
