"""Aggregate paired whole-run and card-use results. Never export annotations or seed IDs."""

import json
from collections import Counter
from statistics import mean

import numpy as np

from v2_env import ROLES, ROOT, load
from v2_signal import V, clean, opt
from v3_data import DEV, TEST, D

CARDS = {
    "Ironclad": ["BLOODLETTING", "JUGGLING_CARD", "THRASH", "BATTLE_TRANCE"],
    "Silent": ["MASTER_PLANNER", "ADRENALINE", "CORROSIVE_WAVE", "NOXIOUS_FUMES_CARD"],
}


def summary(group, c):
    wins = [d for d in group if d["outcome"] == "won"]
    picks = [p for d in group for p in d["path"] if p["type"] == 10]
    late = [p for p in picks if p["act"] == 3]
    out = {
        "n": len(group),
        "wins": len(wins),
        "mean_win_size": round(mean(len(d["deck"]) for d in wins), 2) if wins else None,
        "late_skip": round(mean(p["kinds"][p["selected"]] == 18 for p in late), 4)
        if late
        else None,
        "human_joy": None,
    }
    out["combat_changes"] = sum(
        e["teacher"] != e["selected"] for d in group for e in d.get("combat", [])
    )
    if "stamp" in group[0]:
        scale = float(group[0]["stamp"].split("-")[1])
        out["retrieval_changes"] = sum(
            p["selected"]
            != int(
                np.argmax(
                    np.array(p["new"], dtype="f")
                    + scale * np.array(p["delta"], dtype="f")
                    + np.asarray(p.get("correction", 0), dtype="f")
                )
            )
            for p in picks
        )
    out["cards"] = {}
    for k in CARDS[c]:
        count = Counter(
            {
                "offers": 0,
                "picks": 0,
                "runs": 0,
                "played": 0,
                "boss": 0,
                "won": 0,
                "won_boss": 0,
            }
        )
        for d in group:
            start = None
            for p in d["path"]:
                if p["type"] != 10:
                    continue
                options = [
                    i
                    for i, t in enumerate(p["kinds"])
                    if t == 17 and V[opt(p, i)][1] == k
                ]
                if not options:
                    continue
                count["offers"] += 1
                if p["selected"] in options:
                    count["picks"] += 1
                    if start is None:
                        start = p["seen"]
            if start is None:
                continue
            play = [
                t
                for t in d["trace"][start:]
                if t[6] == "play" and t[4] and clean(t[4]) == clean(k)
            ]
            boss = any(t[1] == "boss" and t[8] == 3 for t in play)
            count.update(
                runs=1,
                played=int(bool(play)),
                boss=int(boss),
                won=int(d["outcome"] == "won"),
                won_boss=int(boss and d["outcome"] == "won"),
            )
        out["cards"][k] = dict(count)
    return out


def report(tag, phase, seeds=None, folders=None):
    if seeds is None:
        if phase not in ("dev", "test"):
            raise ValueError(phase)
        seeds = DEV if phase == "dev" else TEST
    if folders is None:
        folders = (ROOT / "test_blend", D / tag / phase)
    result = {}
    for c in ROLES:

        def read(folder, c=c):
            ds = [load(folder / f"{c}-{s}.gz") for s in seeds]
            assert all(
                (d["role"], d["seed"]) == (c, s) and d["outcome"] in ("won", "lost")
                for s, d in zip(seeds, ds, strict=True)
            )
            return ds

        a, b = read(folders[0]), read(folders[1])
        assert len({r["stamp"] for r in b}) == 1
        gains = sum(
            x["outcome"] == "lost" and y["outcome"] == "won"
            for x, y in zip(a, b, strict=True)
        )
        losses = sum(
            x["outcome"] == "won" and y["outcome"] == "lost"
            for x, y in zip(a, b, strict=True)
        )
        result[c] = {
            "v2": summary(a, c),
            "v3": summary(b, c),
            "gained": gains,
            "lost": losses,
        }
    return result


if __name__ == "__main__":
    import sys

    tag, phase = sys.argv[1:]
    out = report(tag, phase)
    (D / f"{tag}-{phase}.json").write_text(json.dumps(out, indent=2))
    for c, row in out.items():
        print(c, row["v3"])
