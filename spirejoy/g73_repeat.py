"""Probe whether full or wider search wins repeat under new sampling streams."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import STREAM, encode
from g53_screen import execute
from g73_eval import file, read
from g73_play import ARMS, configured, folder
from v8_collect import digest

ACTORS = ("full", "block")
STREAMS = range(731001, 731065)


def trial(job):
    k, h, s, u = job
    cfg = ARMS[k]
    c, e = configured(
        folder(cfg), h, s, u, cfg.horizon, cfg.mode, bool(cfg.graph), False
    )
    g = json.loads(execute(c, e).stdout)
    if g["retry"] or g["practice"] or g["restart62"] or "cap" in g:
        raise ValueError("incomplete trajectory")
    return {
        "setting": k,
        "stream_id": u,
        "floor": g["floor"],
        "won": int(g["won"]),
        "boss_clears": sum(
            b["room"] == "boss" and b["cleared"] for b in g["bosses"].values()
        ),
    }


def main(n):
    out = {
        "code": digest(Path(__file__)),
        "files": {k: digest(file(k)) for k in ACTORS},
        "runs": [],
    }
    data = {k: read(k) for k in ACTORS}
    roots = sorted(
        {
            (h, r["opening"])
            for a in data.values()
            for h, v in a.items()
            for r in v
            if r["won"]
        }
    )
    with ProcessPoolExecutor(n) as pool:
        for h, s in roots:
            rows = list(
                pool.map(
                    trial, [(k, h, s, u) for k in ACTORS for u in (STREAM, *STREAMS)]
                )
            )
            for k in ACTORS:
                original = next(r for r in data[k][h] if r["opening"] == s)
                check = next(
                    r for r in rows if r["setting"] == k and r["stream_id"] == STREAM
                )
                if any(original[f] != check[f] for f in ("floor", "won")):
                    raise ValueError("reference mismatch")
            out["runs"].append(
                {
                    "hero": h,
                    "opening": s,
                    "extra": [v for v in rows if v["stream_id"] != STREAM],
                }
            )
    Path("results/graph73-repeat.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
