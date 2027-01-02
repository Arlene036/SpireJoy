"""Audit first multi-option plays of each turn after the first Act 3 boss win.

This is conditioned on training openings, never a full-run evaluation.
"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import g135_late as late
import g135_play as play
from g26_eval import encode
from g134_bank import REPS, sweep
from v8_collect import digest

LATE = Path("results/graph135-late.json")


def probe(g, h, s, k, stream):
    battles = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    bosses = [i for i, r in enumerate(battles) if r["act"] == 3 and r["room"] == "boss"]
    if not bosses or not battles[bosses[0]]["cleared"]:
        return None
    if g["won"] or len(bosses) != 2 or battles[bosses[1]]["cleared"]:
        raise ValueError("unexpected outcome after first boss")
    idx = bosses[1]
    c, e = play.settings(k, h, s, False)
    e.update(SPIRE_STREAM=str(stream), SPIRE_TRAIL54="1")
    turns = {}
    for item in g["probes51"]:
        i, battle, turn, kind = item[:4]
        size = g["trace54"][i][2]
        if battle != idx or kind != 1 or size < 2 or turn in turns:
            continue
        menu, _ = sweep(c, e, g["trace54"][:i], kind, size, idx, g, item)
        if menu["caps"] or menu["act"] != 3:
            raise ValueError("invalid ending")
        turns[turn] = [sum(v[a][6] for v in menu["values"]) for a in range(size)]
    return {"stream": stream, "turns": turns}


def audit(job):
    state, row = job
    h, s, option, pre, past, idx, obs, _ = state
    k = row["actor"]
    matches = []
    for stream in late.STREAMS:
        g = late.run(k, h, s, stream, pre, obs)
        if (
            any(g["bosses"][key] != x for key, x in past.items())
            or late.probe(g, len(pre))[1] != idx
        ):
            raise ValueError("different prefix")
        item = probe(g, h, s, k, stream)
        if item is not None:
            matches.append(item)
    if len(matches) != row["counts"]["boss_won"]:
        raise ValueError("lost ending")
    print(h, s, k, option, len(matches), flush=True)
    return {"hero": h, "opening": s, "actor": k, "option": option, "matches": matches}


def main(n):
    previous = json.loads(LATE.read_text())
    if previous["actors"] != {k: play.stamp(k) for k in late.ACTORS}:
        raise ValueError("actor drift")
    selected = [v for v in previous["branches"] if v["counts"]["boss_won"]]
    starts = sorted({("train", v["hero"], v["opening"]) for v in selected})
    with ProcessPoolExecutor(n) as pool:
        states = {
            (r[0], r[1], r[2]): r
            for group in pool.map(late.record, starts)
            for r in group
        }
        rows = list(
            pool.map(
                audit,
                [(states[v["hero"], v["opening"], v["option"]], v) for v in selected],
            )
        )
    totals = Counter()
    for row in rows:
        for m in row["matches"]:
            victories = sum(sum(x) for x in m["turns"].values())
            totals.update(
                endings=1, with_menu=int(bool(m["turns"])), with_win=int(victories > 0)
            )
            for actions in m["turns"].values():
                totals.update(
                    menus=1,
                    options=len(actions),
                    rollouts=REPS * len(actions),
                    wins=sum(actions),
                    different=int(max(actions) > min(actions)),
                )
    result = {
        "late": digest(LATE),
        "streams_per_action": REPS,
        "rows": rows,
        "totals": totals,
    }
    Path("results/graph135-finish.json").write_text(encode(result) + "\n")
    print(totals)


if __name__ == "__main__":
    main(int(sys.argv[1]))
