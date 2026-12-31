"""Post-hoc only. Diagnose concentration of late credit by distinct training opening."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import HEROES, encode
from g53_screen import execute
from g102_schedule import schedule
from g103_play import BASE, TEST, home, settings, stamp
from joyrm.paired103 import battles, summaries
from v8_collect import digest

KEYS = ("control", "full", "peak")


def summarize(items):
    out = {}
    for h in HEROES:
        subset = [r for r in items if r["hero"] == h]
        wins = Counter()
        group = Counter()
        keys = set()
        selected = 0
        arms = 0
        high = 0
        for r in subset:
            s = r["opening"]
            n = r["options"]
            if len(r["values"]) != 4 * n or n < 2:
                raise ValueError("incomplete fork")
            group[s] += 4 * n
            for t, v in enumerate(r["values"]):
                if v[0]:
                    wins[s] += 1
                    keys.add((s, r["at"]))
                    selected += int(t % n == r["chosen"])
                    arms += int(t // n == 0 and t % n == r["chosen"])
                    high += int(v[1] >= 0.7)
        out[h] = {
            "roots": len(subset),
            "openings": len(group),
            "continuations": sum(group.values()),
            "won": sum(wins.values()),
            "winning_roots": len(keys),
            "winning_openings": len(wins),
            "wins_by_opening": sorted(wins.values(), reverse=True),
            "wins_on_selected_action": selected,
            "factual_wins": arms,
            "high_by_recorded_score": high,
        }
    return out


def retry(job):
    key, number, (h, s, kind, prefix, _) = job
    cmd, e = settings(key, h, s, False)
    if s in TEST or kind != "late":
        raise ValueError("split")
    j = len(prefix)
    e.update(
        SPIRE_PREFIX62=encode(prefix),
        SPIRE_FORK53="10",
        SPIRE_REPS53="4",
        SPIRE_TRAIL54="1",
        SPIRE_STREAM=str(103800000 + number),
    )
    with TemporaryDirectory(dir=BASE) as folder:
        cmd[5:7] = ["sweep", Path(folder) / "temp.bin", str(j)]
        g, *arms = map(json.loads, execute(cmd, e).stdout.splitlines())
    dt, chosen, n = g["trace54"][j]
    if (
        dt != 10
        or g["restart62"] != j
        or g["trace54"][:j] != prefix
        or any(a["practice"] or a["retry"] or "cap" in a for a in [g, *arms])
        or [a["fork"] for a in arms]
        != [[j, 3, b, i, n] for b in range(4) for i in range(n)]
        or any(g[k] != arms[chosen][k] for k in ("won", "bosses", "deck", "floor"))
    ):
        raise ValueError("mismatched suffix")
    values = [[int(a["won"]), summaries(battles(a))["old"]] for a in arms]
    return {
        "hero": h,
        "opening": s,
        "at": j,
        "options": n,
        "chosen": chosen,
        "values": values,
    }


def run(n):
    jobs = [x for b in schedule("full")[104:] for x in b if x[2] == "late"]

    def menu(x):
        return (x["hero"], x["opening"], x["at"])

    expected = [(h, s, len(cut)) for h, s, _, cut, _ in jobs]
    result = {}
    train_ids = set()
    with ThreadPoolExecutor(n) as pool:
        for key in KEYS:
            journal = home(key) / "train.jsonl"
            b = list(map(json.loads, journal.read_text().splitlines()))
            orig = [x for t in b for x in t["outcomes"] if x["phase"] == "late"]
            flag = {x["opening"] for x in orig if any(v[0] for v in x["values"])}
            train_ids.update(flag)
            if list(map(menu, orig)) != expected or sum(
                v[0] for x in orig for v in x["values"]
            ) != sum(c["fork_wins"] for t in b for c in t["all_forks"].values()):
                raise ValueError("expected all favorable outcomes in late bank")
            fresh = list(pool.map(retry, [(key, i, x) for i, x in enumerate(jobs)]))
            if list(map(menu, fresh)) != expected:
                raise ValueError("different cut")
            result[key] = {
                "source": digest(journal),
                "actor": stamp(key),
                "train": summarize(orig),
                "new_streams": summarize(fresh),
                "wins_outside_own_training_winners": sum(
                    v[0] for x in fresh if x["opening"] not in flag for v in x["values"]
                ),
            }
            print(key, result[key]["new_streams"], flush=True)
    out = {
        "source": digest(Path(__file__)),
        "actors": result,
        "different_winning_openings_in_training": len(train_ids),
    }
    Path("results/graph103-late.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
