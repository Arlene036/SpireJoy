"""Post-hoc challenge. Replay two high-scoring losses without changing the build."""

import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

import g130_play as play
from g26_eval import encode
from g53_screen import execute
from g65_panel import paired
from g130_follow import BIN, rollout
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

ACTORS = ("parent", "fused", "direct", "dense", "dense_net")
REPS = 64


def prepare(h, rows):
    eligible = [r for r in rows if r["met_boss"] and not r["act1"] and not r["cap"]]
    r = max(eligible, key=lambda x: x["complete_j"])
    s = r["opening"]
    src = play.path("parent", h, s)
    if digest(src) != r["event_hash"]:
        raise ValueError("event hash")
    record = json.loads(zlib.decompress(src.read_bytes()))
    c, e = play.settings("parent", h, s, False)
    e.update(SPIRE_TRAIL54="1")
    g = json.loads(execute(c, e).stdout)
    if any(g[k] != record[k] for k in ("picks", "bosses", "deck", "floor")):
        raise ValueError("mismatched parent")
    j, act, _, idx, room = g["gates54"][-1]
    if (act, room) != (1, "boss") or g["bosses"][str(idx)]["cleared"]:
        raise ValueError("not an act 1 boss loss")
    before = g["trace54"][:j]
    boss = g["bosses"][str(idx)]
    ctx = {
        "eligible": len(eligible),
        "source_digest": r["event_hash"],
        "cards": g["deck"],
        "foe": boss["boss"],
        "original_j": r["complete_j"],
        "fights": len(g["bosses"]),
        "boss_score": scalar(credit(boss, limit=window(boss, True))[0]),
    }
    return ctx, (h, s, before, idx)


def trial(job):
    k, rep, h, s, prefix, idx = job
    g = rollout(k, h, s, prefix, 1000 + rep)
    b = g["bosses"][str(idx)]
    if b["act"] != 1 or b["room"] != "boss" or "cap" in g:
        raise ValueError("bad replay")
    identity = (
        b["boss"],
        b["original"],
        b["zones"][0],
        b["events"][: b["zones"][0][0]],
        [g["bosses"][str(i)] for i in range(idx)],
    )
    from hashlib import sha256

    return (
        sha256(encode(identity).encode()).hexdigest(),
        int(b["cleared"]),
        scalar(credit(b, limit=window(b, True))[0]),
        b["turns"],
    )


def main(n):
    out = {
        "source": {
            str(f): digest(Path(f))
            for f in (
                "g130_boss.py",
                "g130_follow.py",
                "g130_play.py",
                "joyrm/settled30.py",
                play.file("parent"),
                BIN,
            )
        },
        "actors": {k: play.stamp(k) for k in ACTORS},
        "repetitions": REPS,
    }
    with ProcessPoolExecutor(n) as pool:
        for h, rows in play.read("parent").items():
            ctx, prefix = prepare(h, rows)
            result = {}
            identities = set()
            for k in ACTORS:
                samples = list(pool.map(trial, [(k, i, *prefix) for i in range(REPS)]))
                checks, w, j, t = zip(*samples, strict=True)
                identities.update(checks)
                if len(identities) != 1:
                    raise ValueError("different entry state")
                result[k] = {
                    "clears": sum(w),
                    "score": fmean(j),
                    "turns": fmean(t),
                    "flags": w,
                }
                print(h, k, sum(w), round(fmean(j), 4), flush=True)
            ctx["delta"] = {
                k: paired(
                    [
                        a - b
                        for a, b in zip(
                            v["flags"], result["parent"]["flags"], strict=True
                        )
                    ]
                )
                for k, v in result.items()
            }
            for v in result.values():
                del v["flags"]
            out[h] = ctx | {"actors": result, "entry": identities.pop()}
    Path("results/graph130-boss.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
