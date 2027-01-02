"""Recheck fresh wins with unobserved policy streams. Condition on winning openings only."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

from threading import Lock

import g103_repeat as replay
from g26_eval import encode
from g100_wins import review
from g144_play import ARMS, BASE, NORMAL, file, read, settings, stamp
from v8_collect import digest

STREAMS = range(144001, 144065)


_runtime = Lock()


def locked_settings(*args):
    # The settings adapter temporarily changes the runtime binding.
    with _runtime:
        return settings(*args)


def check(k, h, s, pool):
    path = BASE / f"rep-{k}-{h}-{s}.json"
    signature = {
        "source": digest(Path(__file__)),
        "runner": digest(Path("g103_repeat.py")),
        "actor": stamp(k),
        "opening": s,
        "hero": h,
    }
    if not path.exists():
        answer = replay.repeat(k, h, s, pool)
        path.write_text(encode([signature, answer]) + "\n")
    meta, result = json.loads(path.read_text())
    if meta != signature or result["results"]["n"] != len(STREAMS):
        raise ValueError("rerun mismatch")
    return result


def main(n, keys):
    wins = []
    for k in keys:
        for line in file(k).read_text().splitlines()[1:]:
            r = json.loads(line)
            if r["won"]:
                if r not in read(k)[r["hero"]]:
                    raise ValueError("unmatched winner")
                wins.append(review(k, r, settings))
    openings = dict.fromkeys((w["hero"], w["opening"]) for w in wins)
    tested = []
    with (
        patch.multiple(replay, settings=locked_settings, stamp=stamp, STREAMS=STREAMS),
        ThreadPoolExecutor(n) as pool,
    ):
        for h, s in openings:
            for k in dict.fromkeys(
                (
                    *NORMAL,
                    *(w["key"] for w in wins if (w["hero"], w["opening"]) == (h, s)),
                )
            ):
                r = check(k, h, s, pool)
                tested.append(r)
                print(k, h, s, r["results"], flush=True)
    if tuple(keys) == tuple(ARMS):
        out = {
            "source": digest(Path(__file__)),
            "files": {k: digest(file(k)) for k in keys},
            "dependencies": {
                p: digest(Path(p))
                for p in (
                    "g103_repeat.py",
                    "g100_wins.py",
                    "g144_play.py",
                )
            },
            "verified": wins,
            "reruns": tested,
        }
        Path("results/graph144-wins.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:] or ARMS)
