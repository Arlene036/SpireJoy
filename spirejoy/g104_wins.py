"""Verify every winning trajectory and re-sample each opening under all four settings."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import g103_repeat as replay
from g26_eval import encode
from g100_wins import review
from g104_eval import file
from g104_play import ARMS
from g104_play import settings as primary
from g104_play import stamp as original
from g104_temperature import EXTRA, KEYS, read
from g104_temperature import settings as alt
from g104_temperature import stamp as other
from v8_collect import digest


def settings(k, h, s, audit=True):
    return (alt if k in EXTRA else primary)(k, h, s, audit)


def stamp(k):
    return (other if k in EXTRA else original)(k)


def main(n):
    keys = (*ARMS, *EXTRA)
    wins = []
    for k in keys:
        for line in file(k).read_text().splitlines()[1:]:
            r = json.loads(line)
            if r["won"]:
                if r not in read(k)[r["hero"]]:
                    raise ValueError("unmatched winner")
                wins.append(review(k, r, settings))
    if len({(w["hero"], w["opening"]) for w in wins}) != len(wins):
        raise ValueError("repeated opening, group first")
    print("Verified", [(w["key"], w["j"], w["mean_by_act"]) for w in wins], flush=True)
    with (
        patch.multiple(
            replay, settings=settings, stamp=stamp, STREAMS=range(104001, 104065)
        ),
        ThreadPoolExecutor(n) as pool,
    ):
        repeated = [
            replay.repeat(k, r["hero"], r["opening"], pool) for r in wins for k in KEYS
        ]
    out = {
        "source": digest(Path(__file__)),
        "files": {k: digest(file(k)) for k in keys},
        "dependencies": {
            p: digest(Path(p))
            for p in ("g103_repeat.py", "g100_wins.py", "g104_temperature.py")
        },
        "verified": wins,
        "reruns": repeated,
    }
    Path("results/graph104-wins.json").write_text(encode(out) + "\n")
    for r in repeated:
        print(r["key"], r["results"])


if __name__ == "__main__":
    main(int(sys.argv[1]))
