"""Post-hoc, single-state discard probe. No replay in training or scoring."""

import json
import zlib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import g133_play as play
from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g122_salt import BIN
from g129_startup import observe
from v8_collect import digest
from v9_data import decode

HERO = "Silent"
SEED = 318100064
INDEX = 210
BATTLE = "8"
EVENT = 110
REPEATS = 32


def main():
    p = play.path("guard", HERO, SEED)
    rows = play.read("guard")[HERO]
    r = next(r for r in rows if r["opening"] == SEED)
    if digest(p) != r["event_hash"]:
        raise ValueError("stale example")
    orig = json.loads(zlib.decompress(p.read_bytes()))
    c, e = play.settings("guard", HERO, SEED, False)
    e["SPIRE_TRAIL54"] = "1"
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "trace"
        c[5:7] = ["trace-cal", path]
        root = json.loads(execute(c, e).stdout)
        if root["bosses"] != orig["bosses"] or root["picks"] != orig["picks"]:
            raise ValueError("unmatched natural example")
        row = next(r for r in decode(path) if r["index"] == INDEX)
    if not (
        row["is_combat"]
        and row["sample"]
        and row["dtype"] == 2
        and (row["cls_kind"] == 6).all()
    ):
        raise ValueError("not a sampled choice")
    b = root["bosses"][BATTLE]
    ids = vocab()
    logits = row["logits"].astype(float)
    prob = np.exp(logits - np.logaddexp.reduce(logits))
    mark = b["observed"][EVENT][1]
    pick = root["trace54"][INDEX]
    if pick != [2, row["a"], len(logits)]:
        raise ValueError("different selection")
    res = {
        "actor": play.stamp("guard"),
        "files": {
            str(f): digest(Path(f))
            for f in (
                "g133_choice.py",
                "g129_startup.py",
                "v9_data.py",
                p,
                BIN,
                "g129_bank.py",
                "g130_teacher.py",
                "g131_open.py",
                "../sts2-rs/crates/sts2-e2e/src/schema.rs",
                "../sts2-rs/crates/sts2-e2e/src/tokens.rs",
            )
        },
        "opening": SEED,
        "index": INDEX,
        "repeats": REPEATS,
        "boss": b["boss"],
        "turn": b["events"][EVENT][1][0],
        "picked": row["a"],
        "original": observe(b),
        "options": [],
    }
    for a, idx in enumerate(row["cls_tok"]):
        flags = Counter()
        key = name(ids[int(row["cat"][idx, 17])][1])
        sly = bool(row["cont"][idx, 9])
        prefix = root["trace54"][:INDEX] + [[2, a, len(logits)]]
        seen = set()
        for rep in range(REPEATS):
            c, e = play.settings("guard", HERO, SEED, False)
            c[0] = BIN
            stream = 133300000 + rep
            e.update(
                SPIRE_TRAIL54="1",
                SPIRE_PREFIX62=encode(prefix),
                SPIRE_STREAM=str(stream),
                SPIRE_SAMPLE122=str(1000000007 * stream + SEED),
            )
            g = json.loads(execute(c, e).stdout)
            t = g["bosses"][BATTLE]
            if (
                g["retry"]
                or g["practice"]
                or "cap" in g
                or g["restart62"] != INDEX + 1
                or g["trace54"][: INDEX + 1] != prefix
                or t["events"][:EVENT] != b["events"][:EVENT]
                or t["observed"][EVENT][1] != mark
            ):
                raise ValueError("changed prefix")
            ev = t["events"][EVENT][1][3]
            if ev[0] != "discard" or key != ev[2] or sly != (ev[1] in mark):
                raise ValueError("unexpected selection identity")
            seen.add(ev[1])
            nxt = t["events"][EVENT + 1][1][3]
            trigger = nxt[:4] == ["play", ev[1], key, True]
            grade = observe(t)
            flags.update(
                trigger=int(trigger),
                wins=int(t["cleared"]),
                any_later=int(grade["marked_auto"] > 0),
                score=grade["battle_score"],
            )
        if len(seen) != 1:
            raise ValueError("different card instances")
        res["options"].append(
            {
                "index": a,
                "uid": seen.pop(),
                "key": key,
                "sly": sly,
                "prob": float(prob[a]),
                "stats": flags,
            }
        )
        print(res["options"][-1], flush=True)
    Path("results/graph133-choice.json").write_text(encode(res) + "\n")


if __name__ == "__main__":
    main()
