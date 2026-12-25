"""Counterchecks on fresh openings. Selection, policy and rollouts are frozen."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g28_rollout import collect as previous
from g30_rollout import PRE, collect, extended
from joyrm.settled30 import credit, trace


def probe(job):
    h, seed = job
    r, g = collect(PRE, h, seed, STREAM)
    old, z = previous(PRE, h, seed, STREAM)
    if r != old or z["picks"] != g["picks"] or z["deck"] != g["deck"]:
        raise ValueError("observer changed results")
    level = extended(g)["joy"] - r["joy"]
    c = Counter(runs=1, delta=level, changed_runs=int(level > 1e-9))
    for b in g["bosses"].values():
        _, info = credit(b)
        c.update(info)
        c.update(fights=1, shifted=len(trace(b, shifted=True)[0]))
        for _, (t, _, _, e) in b["events"]:
            if t <= 8 and e[0] == "hit" and not e[4] and e[5][0] is None:
                c["neutral_hits"] += int(e[2] > max(0, e[3]))
    return c


def timing():
    cases = {}
    for s in (119303197, 119303359, 119901263, 119303282):
        _r, g = collect(PRE, "Silent", s, STREAM)
        totals = Counter()
        for b in g["bosses"].values():
            ev = b["events"]
            seen = set()
            for i, (t, _, _, e) in ev:
                if e[0] == "power" and e[1] == "CorrosiveWave" and e[3]:
                    seen.add(t)
                    totals["installs"] += 1
                if seen and e[0] == "draw" and not e[3] and t <= 8:
                    totals["later_draw"] += 1
                    totals["same_turn"] += int(t in seen)
                    totals["active_draw"] += int(
                        any(k == "CorrosiveWave" for _, lst in e[4] for k, _, _ in lst)
                    )
                if e[0] == "flash" and e[1] == "MasterPlanner" and i + 1 < len(ev):
                    totals["new_marks"] += len(
                        set(b["observed"][i + 1][1]) - set(b["observed"][i][1])
                    )
                if e[0] == "play" and e[3] and e[1] in b["observed"][i][1]:
                    totals["marked_auto"] += 1
        cases[s] = dict(totals)
    return cases


def main():
    data = {"model": identity(PRE), "review": timing()}
    with ThreadPoolExecutor(5) as pool:
        for h in HEROES:
            x = Counter()
            for row in pool.map(probe, [(h, s) for s in range(120000000, 120000256)]):
                x.update(row)
            data[h] = dict(x)
    print(data)
    Path("results/graph30-probe.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    main()
