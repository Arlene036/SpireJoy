"""Post-hoc event ordering check, separate from the training score."""

import json
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import g143_play as play
from g26_eval import encode
from joyrm.realized import timeline
from joyrm.reuse140 import observe
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def after(levels, opening, paid):
    """Count distinct paid play starts with an earlier elevated observation."""
    floor = max(0, levels[opening])
    above = {i for i in range(opening + 1, len(levels)) if levels[i] > floor}
    if not above:
        return {}
    start = min(above)
    later = sum(i in above and i > start for i in set(paid))
    return {"rose": 1, "later": int(later > 0), "twice": int(later >= 2)}


def inspect(b):
    seq, plays = timeline(b)
    if len(seq) != len(b["strength"]):
        raise ValueError("mismatched streams")
    paid = {
        node
        for event, node, amount in raw(b, window(b, True), True)["ledger"]
        if seq[event][1][3][0] == "hit"
        and amount > 0
        and node in plays
        and not plays[node].auto
    }
    data = observe(b)
    return {
        "fights": 1,
        **after(b["strength"], b["opening_index"], paid),
        "burns": int(bool(data.get("multiple_active_burns"))),
        "burns_redraw": int(
            bool(data.get("multiple_active_burns") and data.get("redraw"))
        ),
        "burns_between": int(
            bool(data.get("multiple_active_burns") and data.get("between"))
        ),
    }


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
                "g143_sequence.py",
                "g143_play.py",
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
            [
                (k, wait)
                for k in sorted(
                    play.NORMAL,
                    key=(
                        "parent",
                        "joint",
                        "search",
                        "fit",
                        "binary",
                        "practice",
                        "input",
                        "bare",
                    ).index,
                )
            ],
        ):
            doc["records"][k] = records
            doc["groups"].update(groups)
    Path("results/graph143-sequence.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), "--wait" in sys.argv[2:])
