"""Held fixed choices from the common parent. No outcomes enter the probe."""

import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

from joy16_eval import check
from kg_run import BIN, ROLES, ROOT, digest, inspect, read, weights, write
from v9_data import decode

HERE = ROOT / "fixed"
STARTS = range(97130000, 97130024)


def stamp():
    return list(map(digest, [BIN, *weights("parent")]))


def collect():
    HERE.mkdir(exist_ok=True)
    write(HERE / "inputs.json", stamp())
    a, b, d = weights("parent")
    src = check("dev", "joy16")

    def fetch(key):
        h, s = key
        name = HERE / f"{h}-{s}.gz"
        if not name.exists():
            blob = subprocess.check_output(
                [BIN, a, b, h, str(s), "panel", name.with_suffix(".bin"), "--draft", d],
                env=dict(os.environ, SPIRE_K="0"),
            )
            tmp = name.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(blob, mtime=0))
            tmp.replace(name)
        (g,) = read(name)
        (ref,) = read(src / name.name)
        if [p[:4] for p in g["picks"]] != [p[:4] for p in ref["picks"]] or (
            g["won"],
            g["deck"],
        ) != (ref["won"], ref["deck"]):
            raise ValueError("changed parent")
        print(h, s, len(g["picks"]), flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, [(h, s) for s in STARTS for h in ROLES]))
    print("verified")


def fixed():
    if json.loads((HERE / "inputs.json").read_text()) != stamp():
        raise ValueError("different parent")
    for h in ROLES:
        for s in STARTS:
            name = HERE / f"{h}-{s}.gz"
            (g,) = read(name)
            audit = inspect(g, 0, False)
            for p, q, r in zip(
                g["picks"], g["kg"], decode(name.with_suffix(".bin")), strict=True
            ):
                act, floor, options, c, i = p
                if r["index"] != i or r["a"] != c or r["dtype"] != 10:
                    raise ValueError("unmatched choice")
                if list(r["cls_kind"]) != [17, 17, 17, 18]:
                    continue
                yield h, s, floor, dict(r, opts=options, act=act), q[1], audit[i][0]


if __name__ == "__main__":
    collect()
