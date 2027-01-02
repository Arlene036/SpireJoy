"""New streams at promising training prefixes. No checkpoint selection."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import g135_late as late
import g135_play as play
from g26_eval import encode
from joyrm.settled30 import evaluate
from v8_collect import digest

FINISH = Path("results/graph135-finish.json")
STREAMS = range(135800000, 135800032)


def candidates(data):
    for r in data["rows"]:
        for m in r["matches"]:
            for turn, w in m["turns"].items():
                if sum(w):
                    yield r, m["stream"], int(turn), w


def tasks(data):
    for row, stream, turn, wins in candidates(data):
        k = row["actor"]
        h, s = row["hero"], row["opening"]
        if s in play.TEST:
            raise ValueError("evaluation opening")
        state = next(x for x in late.record(("train", h, s)) if x[2] == row["option"])
        g = late.run(k, h, s, stream, state[3], state[6])
        idx = len(g["bosses"]) - 1
        if g["bosses"][str(idx)]["room"] != "boss" or g["won"]:
            raise ValueError("not an original loss")
        i = next(
            q[0]
            for q in g["probes51"]
            if q[1:4] == [idx, turn, 1] and g["trace54"][q[0]][2] > 1
        )
        size = g["trace54"][i][2]
        if size != len(wins):
            raise ValueError("menu mismatch")
        past = {j: b for j, b in g["bosses"].items() if int(j) < idx}
        info = {
            "hero": h,
            "opening": s,
            "branch": row["option"],
            "history": stream,
            "turn": turn,
            "index": i,
            "actual": g["trace54"][i][1],
        }
        pre = g["trace54"][:i]
        for a, w in enumerate(wins):
            yield info, k, a, w, pre + [[1, a, size]], past
        for name in dict.fromkeys([k, "guard", "random", "first"]):
            yield info, name, None, None, pre, past


def tally(job):
    info, k, option, initial, prefix, past = job
    h, s = info["hero"], info["opening"]
    c = Counter()
    j = []
    steps = Counter()
    for stream in STREAMS:
        g = late.run(k, h, s, stream, prefix)
        if any(g["bosses"][key] != v for key, v in past.items()):
            raise ValueError("different start")
        steps[g["trace54"][info["index"]][1]] += 1
        if g["won"]:
            j.append(evaluate(g, full=True)["joy"])
        c.update(n=1, wins=int(g["won"]))
    return {
        **info,
        "policy": k,
        "forced_index": option,
        "original_wins": initial,
        "counts": c,
        "actions": {str(a): n for a, n in steps.items()},
        "win_scores": j,
    }


def main(n):
    data = json.loads(FINISH.read_text())
    if data["late"] != digest(Path("results/graph135-late.json")):
        raise ValueError("changed restart study")
    queue = list(tasks(data))
    with ProcessPoolExecutor(n) as pool:
        rows = list(pool.map(tally, queue))
    total = Counter()
    for r in rows:
        group = "natural" if r["forced_index"] is None else "forced"
        total[group + "_trials"] += r["counts"]["n"]
        total[group + "_wins"] += r["counts"]["wins"]
        total[group + "_joy_wins"] += sum(j >= 0.7 for j in r["win_scores"])
        print(r["turn"], r["policy"], r["forced_index"], r["counts"])
    result = {
        "finish": digest(FINISH),
        "streams": list(STREAMS),
        "totals": total,
        "rows": rows,
    }
    Path("results/graph135-confirm.json").write_text(encode(result) + "\n")
    print(total)


if __name__ == "__main__":
    main(int(sys.argv[1]))
