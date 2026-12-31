"""An independent panel of legal-action interventions. Never reuse these in training."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g100_bank as bank
from g26_eval import HEROES, encode
from g53_screen import execute
from g102_play import BASE, TEST, settings, stamp
from g102_schedule import decisions
from v8_collect import digest

FOLDER = BASE / "held"
INDEX = FOLDER / "held.jsonl"
COUNT = 32
START = 253100000
STRATA = ((1, "boss"), (2, "monster"), (1, "elite"))


def prefix(job):
    h, s, a, room = job
    cmd, e = settings("reserve", h, s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_STREAM=str(s + 102701))
    g = json.loads(execute(cmd, e).stdout)
    if g["practice"] or g["retry"] or g["restart62"] or g["end"] != len(g["trace54"]):
        raise ValueError("not a natural run")
    ids = decisions({"gates": g["gates54"], "actions": g["trace54"]}, a, room)
    if ids:
        return [room, h, s, a, 1, g["trace54"][: ids[0]]]
    return None


def lookup():
    return {
        "source": digest(Path(__file__)),
        "collector": digest(Path("g100_bank.py")),
        "prefix": stamp("reserve"),
        "follow": stamp("cold"),
        "count": COUNT,
    }


def freeze(n):
    FOLDER.mkdir(exist_ok=True)
    if INDEX.exists():
        raise FileExistsError(INDEX)
    out = []
    with (
        patch.multiple(bank, FOLDER=FOLDER, settings=settings),
        ThreadPoolExecutor(n) as pool,
    ):
        for idx, (a, room) in enumerate(STRATA):
            for j, h in enumerate(HEROES):
                s = START + 10000 * (2 * idx + j)
                group = []
                for i in range(0, 9990, 16):
                    group.extend(
                        x
                        for x in pool.map(
                            prefix, [(h, s + i + t, a, room) for t in range(16)]
                        )
                        if x
                    )
                    if len(group) >= COUNT:
                        break
                if len(group) < COUNT:
                    raise ValueError("incomplete stratum")
                tasks = group[:COUNT]
                print(h, a, room, "ready", i + 16, flush=True)
                out.extend(zip(tasks, pool.map(bank.collect, tasks), strict=True))
                print(h, a, room, "checked", len(out), flush=True)
    p = INDEX.with_suffix(".partial")
    p.write_text(
        encode(lookup()) + "\n" + "".join(encode([task, v]) + "\n" for task, v in out)
    )
    p.replace(INDEX)


def read():
    head, *entries = map(json.loads, INDEX.read_text().splitlines())
    if head != lookup() or len(entries) != len(STRATA) * COUNT * len(HEROES):
        raise ValueError("unexpected panel settings")
    data = []
    with patch.object(bank, "FOLDER", FOLDER):
        for i, (j, sha) in enumerate(entries):
            room, h, s, a, depth, cut = j
            group = i // COUNT
            p = bank.path(j)
            if (
                digest(p) != sha
                or not START + group * 10000 <= s < START + (group + 1) * 10000
                or h != HEROES[group % 2]
                or (a, room) != STRATA[group // 2]
                or s in TEST
            ):
                raise ValueError("bad test split")
            with np.load(p, allow_pickle=False) as z:
                r = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
            if (
                r["returns"].shape != (3, r["n_classes"], 7)
                or r["index"] != len(cut)
                or not r["is_combat"]
            ):
                raise ValueError("changed decision")
            data.append(dict(r, hero=h, opening=s, room=room, act=a, depth=depth))
    if len({r["opening"] for r in data}) != len(data):
        raise ValueError("reused opening")
    return data


if __name__ == "__main__":
    freeze(int(sys.argv[1]))
    print(len(read()))
