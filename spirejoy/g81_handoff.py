"""Localization only. Release control earlier on each of two selected successful paths."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import HEROES, encode
from g53_screen import execute
from g81_play import BASE, TEST, settings, stamp
from v8_collect import digest

SOURCE = Path("runs/g78/terminal.jsonl")
PLAN = BASE / "plan.json"
ARMS = ("base", "win", "strict", "full")
N = 48


def paths():
    exclude = {x[1] for b in json.loads(PLAN.read_text()) for x in b} | set(TEST)
    chosen = {}
    with SOURCE.open() as src:
        for line in src:
            r = json.loads(line)
            if r.get("won"):
                if r["opening"] in exclude:
                    raise ValueError("training or evaluation overlap")
                chosen.setdefault(r["hero"], r)
    if set(chosen) != set(HEROES):
        raise ValueError("missing hero")
    return chosen


def cuts(r):
    bosses = [x[0] for x in r["gates"] if x[-1] == "boss"]
    drafts = [
        i
        for i, (k, _, n) in enumerate(r["actions"])
        if k == 10 and n > 1 and bosses[1] < i < bosses[2]
    ]
    out = {
        "act2": bosses[1],
        "penultimate": drafts[-2],
        "last": drafts[-1],
        "boss_a": bosses[2],
        "boss_b": bosses[3],
    }
    if len(bosses) != 4 or list(out.values()) != sorted(set(out.values())):
        raise ValueError("unexpected handoff order")
    return out


def play(job):
    key, r, where, at, u = job
    cut = r["actions"][:at]
    cmd, env = settings(key, r["hero"], r["opening"], False)
    env.update(
        SPIRE_PREFIX62=encode(cut), SPIRE_STREAM=str(84000000 + u), SPIRE_TRAIL54="1"
    )
    with TemporaryDirectory() as tmp:
        if where == "last":
            cmd[5:7] = ["sweep", Path(tmp) / "handoff", str(at)]
            env.update(SPIRE_FORK53="10", SPIRE_REPS53="1")
        g, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
    if (
        g["restart62"] != at
        or g["trace54"][:at] != cut
        or any(
            x["retry"] or x["practice"] or ("cap" in x and x["cap"][0] != "turns")
            for x in [g, *arms]
        )
    ):
        raise ValueError("incorrect restart")
    k, idx, n = g["trace54"][at]
    if (k, n) != (r["actions"][at][0], r["actions"][at][2]):
        raise ValueError("changed handoff")
    c = Counter(
        trials=1,
        won=int(g["won"]),
        caps=int("cap" in g),
        reached_last=int(sum(b["room"] == "boss" for b in g["bosses"].values()) == 4),
    )
    if where == "last":
        if [x["fork"] for x in arms] != [[at, 3, 0, i, n] for i in range(n)] or any(
            arms[idx][t] != g[t] for t in ("won", "floor", "bosses", "deck")
        ):
            raise ValueError("unmatched intervention")
        c.update(
            options=n,
            option_wins=sum(int(x["won"]) for x in arms),
            any_win=int(any(x["won"] for x in arms)),
            all_win=int(all(x["won"] for x in arms)),
            branch_caps=sum("cap" in x for x in arms),
        )
    return c


def main(workers):
    selected = paths()
    out = {
        "source": digest(SOURCE),
        "plan": digest(PLAN),
        "code": digest(Path(__file__)),
        "models": {k: stamp(k) for k in ARMS},
        "heroes": {},
    }
    with ThreadPoolExecutor(workers) as pool:
        for h, r in selected.items():
            rows = out["heroes"][h] = {}
            for key in ARMS:
                rows[key] = {}
                for where, at in cuts(r).items():
                    total = Counter()
                    for c in pool.map(play, [(key, r, where, at, u) for u in range(N)]):
                        total.update(c)
                    rows[key][where] = total
                print(
                    h,
                    key,
                    [v["won"] for v in rows[key].values()],
                    rows[key]["last"]["any_win"],
                    flush=True,
                )
    Path("results/graph81-handoff.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
