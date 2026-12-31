"""Audit how a whole-run average treats late payoffs, independently of PPO."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median

from g26_eval import encode
from g53_screen import execute
from g81_reach import OUT
from g81_reach import read as archive
from g108_eval import file, read
from g108_play import settings, stamp
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest


def required(early, remaining):
    if remaining < 1 or not early:
        raise ValueError("insufficient battles")
    return (0.7 * (len(early) + remaining) - sum(early)) / remaining


def examine(job):
    h, s, r, path = job
    c, e = settings("control", h, s, False)
    if path is not None:
        e.update(SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(path))
    g = json.loads(execute(c, e).stdout)
    if (
        g["retry"]
        or g["practice"]
        or (path is not None and (not g["won"] or g["trace54"] != path))
    ):
        raise ValueError("invalid victory replay")
    fights = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    j = [scalar(credit(b, limit=window(b, True))[0]) for b in fights]
    early = [v for v, b in zip(j, fights, strict=True) if b["act"] == 1]
    if not any(b["act"] == 1 and b["room"] == "boss" and b["cleared"] for b in fights):
        raise ValueError("missing boss")
    if path is not None:
        n = len(j) - len(early)
        return {
            "hero": h,
            "battles": len(j),
            "early": len(early),
            "j": mean(j),
            "first": mean(early),
            "later": mean(j[-n:]),
            "need": required(early, n),
            "max_with_prefix": (sum(early) + n) / len(j),
        }
    if (
        g["picks"] != r["picks"]
        or abs(mean(j) - r["complete_j"]) > 1e-6
        or g["restart62"]
    ):
        raise ValueError("score drift")
    return early


def main(n):
    out = {
        "source": digest(Path(__file__)),
        "actor": stamp("control"),
        "file": digest(file("control")),
        "old": digest(OUT),
        "heroes": {},
    }
    with ThreadPoolExecutor(n) as pool:
        for h, rows in read("control").items():
            data = list(
                pool.map(
                    examine, [(h, r["opening"], r, None) for r in rows if r["act1"]]
                )
            )
            result = {"n": len(data), "first": median(map(mean, data))}
            for m in (8, 12, 16):
                need = [required(j, m) for j in data]
                result[str(m)] = {
                    "median": median(need),
                    "impossible": sum(x > 1 + 1e-10 for x in need),
                }
            out["heroes"][h] = result
        out["archived"] = list(
            pool.map(
                examine,
                [
                    (r["hero"], r["opening"], None, r["best"]["actions"])
                    for r in archive()
                    if r["best"]["won"]
                ],
            )
        )
    Path("results/graph108-ceiling.json").write_text(encode(out) + "\n")
    print(out["heroes"], out["archived"])


if __name__ == "__main__":
    main(int(sys.argv[1]))
