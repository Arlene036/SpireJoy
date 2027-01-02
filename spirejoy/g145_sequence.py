"""Post-hoc event ordering check, separate from the training score."""

import json
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import g145_play as play
from g26_eval import encode
from g144_sequence import inspect
from v8_collect import digest


def collect(job):
    k, wait = job
    if wait:
        for _ in range(300):
            if play.file(k).is_file():
                break
            time.sleep(5)

    actors = play.read(k)
    groups = {}
    for h, rows in actors.items():
        counts = Counter()
        for r in rows:
            p = play.path(k, h, r["opening"])
            if digest(p) != r["event_hash"]:
                raise ValueError("mismatched events")
            battles = json.loads(zlib.decompress(p.read_bytes()))["bosses"]
            for b in battles.values():
                if b["room"] == "boss":
                    if not b["events"] or b["opening_index"] >= len(b["strength"]):
                        counts["missing"] += 1
                        continue
                    counts.update(inspect(b))
        groups[h + "/" + k] = dict(counts)
        print(h, k, counts)
    return k, digest(play.file(k)), groups


def main(workers, wait=False):
    doc = {
        "source": {
            str(p): digest(Path(p))
            for p in (
                "g145_sequence.py",
                "g144_sequence.py",
                "g145_play.py",
                "joyrm/reuse140.py",
                "joyrm/realized.py",
                "v9_score.py",
                "joyrm/settled30.py",
            )
        },
        "groups": {},
        "records": {},
    }
    with ProcessPoolExecutor(workers) as pool:
        for k, records, groups in pool.map(
            collect,
            [(k, wait) for k in play.NORMAL],
        ):
            doc["records"][k] = records
            doc["groups"].update(groups)
    Path("results/graph145-sequence.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), "--wait" in sys.argv[2:])
