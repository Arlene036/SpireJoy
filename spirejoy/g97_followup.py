"""Post-training diagnostic only. Try all legal moves on natural setup hands."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()


import g90_recheck as probe
import g92_followup as previous
import g94_examples as examples
from g26_eval import encode
from g29_usage import name, vocab
from g90_recheck import HERO, TARGETS
from g92_followup import aggregate, check
from g97_eval import file, read
from g97_play import settings, stamp
from v8_collect import digest


def main(n):
    result = {
        "source": digest(Path(__file__)),
        "reader": digest(Path("g92_followup.py")),
        "branch": digest(Path("g90_recheck.py")),
        "fields": [
            "battle_clear",
            "terminal_joy",
            "battle_joy",
            "through",
            "after",
            "win",
        ],
        "actors": {},
    }
    for k in ("full", "practice"):
        games = read(k)[HERO]
        tasks = []
        for t in TARGETS:
            ids = [
                i for i, (kind, v) in vocab().items() if kind == "card" and name(v) == t
            ]
            tasks.extend((k, r, t, ids) for r in games if t in r["usage"])

        def binding(_, h, s, audit, arm=k):
            return settings(arm, h, s, audit)

        with (
            patch.object(previous, "settings", settings),
            patch.object(probe, "settings", binding),
            ThreadPoolExecutor(n) as pool,
        ):
            rows = list(pool.map(check, tasks))
        result["actors"][k] = {
            "actor": stamp(k),
            "data": digest(file(k)),
            "cards": {
                t: aggregate([g for key, g in rows if key == t]) for t in TARGETS
            },
        }
    with patch.multiple(examples, read=read, settings=settings):
        result["examples"] = list(examples.examples())
        result["reader_examples"] = digest(Path("g94_examples.py"))
    Path("results/graph97-followup.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
