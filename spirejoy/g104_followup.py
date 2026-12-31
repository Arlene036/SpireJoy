"""Evaluate naturally drafted setups with independent continuations. No training imports."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import g90_recheck as probe
import g92_followup as reader
import g94_examples as examples
from g26_eval import encode
from g29_usage import name, vocab
from g90_recheck import HERO, TARGETS
from g104_eval import file, read
from g104_play import CELLS, settings, stamp
from v8_collect import digest


def examine(k, n):
    games = read(k)[HERO]
    tasks = []
    for t in TARGETS:
        ids = [i for i, (kind, v) in vocab().items() if kind == "card" and name(v) == t]
        tasks.extend((k, r, t, ids) for r in games if t in r["usage"])

    def binding(_, h, s, audit):
        return settings(k, h, s, audit)

    with (
        patch.object(reader, "settings", settings),
        patch.object(probe, "settings", binding),
        patch.multiple(examples, read=lambda _: {HERO: games}, settings=binding),
        ThreadPoolExecutor(n) as pool,
    ):
        rows = list(pool.map(reader.check, tasks))
        cases = [list(r[1:]) for r in examples.examples()]
    return {
        "data": digest(file(k)),
        "actor": stamp(k),
        "examples": cases,
        "cards": {
            t: reader.aggregate([g for label, g in rows if t == label]) for t in TARGETS
        },
    }


if __name__ == "__main__":
    result = {
        "source": digest(Path(__file__)),
        "fields": [
            "battle_clear",
            "terminal_joy",
            "battle_joy",
            "through",
            "after",
            "win",
        ],
        "dependencies": {
            p: digest(Path(p))
            for p in ("g90_recheck.py", "g92_followup.py", "g94_examples.py")
        },
        "actors": {},
    }
    for k in CELLS:
        result["actors"][k] = examine(k, int(sys.argv[1]))
        print(k, result["actors"][k]["cards"].keys(), flush=True)
    Path("results/graph104-followup.json").write_text(encode(result) + "\n")
