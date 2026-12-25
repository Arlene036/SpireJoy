"""Exploratory upper bound from changing one earlier reward on a failed boss path."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g30_rollout import collect
from g32_counter import BIN, earlier, forced
from g32_probe import CHECK, PRE, episode
from v8_collect import digest


def inspect(job):
    h, s = job
    _, g = collect(PRE, h, s, STREAM)
    loss = earlier(g)
    if loss is None:
        return Counter()
    k, b, menus = loss
    if b["room"] != "boss" or not menus:
        return Counter()
    original = episode(PRE, h, s)
    if original["bosses"] != g["bosses"]:
        raise ValueError("different factual combat")
    tactical = any(x[2] for x in original["practice"][k][2:])
    result = Counter(lost=1)
    gains = set()
    outcomes = set()
    for p, i in enumerate(menus):
        factual, branches = forced(h, s, i)
        if factual["bosses"] != g["bosses"]:
            raise ValueError("trajectory changed")
        choice = next(r[3] for r in g["picks"] if r[-1] == i)
        graph = next(r for r in g["kg"] if r[0] == i)
        policy = graph[-1]
        prior = [float(a) - float(b) for a, b in zip(policy, graph[3], strict=True)]
        hit = False
        for idx, j in enumerate(branches):
            if choice == idx:
                continue
            result["alternatives"] += 1
            same = [
                f
                for f in j["bosses"].values()
                if f["act"] == b["act"]
                and f["room"] == "boss"
                and f["boss"] == b["boss"]
            ]
            if not same:
                continue
            result["reach_again"] += 1
            if any(f["cleared"] for f in same):
                result["successful_alternatives"] += 1
                hit = True
                if abs(prior[idx] - prior[choice]) < 1e-4:
                    outcomes.add("level")
                elif prior[idx] > prior[choice]:
                    outcomes.add("higher")
                else:
                    outcomes.add("lower")
                if idx == max(range(len(policy)), key=policy.__getitem__):
                    outcomes.add("top")
        result["menus"] += 1
        if hit:
            gains.add(p)
    result.update(
        solved=int(bool(gains)),
        any_middle=int(any(0 < i < len(menus) - 1 for i in gains)),
        edge=int(bool(gains & {0, len(menus) - 1})),
        mixed=int(tactical and bool(gains)),
        only_combat=int(tactical and not gains),
        only_menu=int(not tactical and bool(gains)),
        neither=int(not tactical and not gains),
    )
    result.update(outcomes)
    return result


def main(workers):
    data = {"actor": identity(PRE), "binary": digest(BIN)}
    with ThreadPoolExecutor(workers) as pool:
        for h in reversed(HEROES):
            data[h] = sum(pool.map(inspect, [(h, s) for s in CHECK]), Counter())
            print(h, data[h], flush=True)
    Path("results/graph32-all.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
