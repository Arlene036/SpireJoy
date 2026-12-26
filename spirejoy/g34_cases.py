"""Recheck all Act 2 boss encounters with frozen boss starts and 12 whole-run resamples."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode, identity
from g32_probe import episode
from g33_cases import REPEATS, rerun, summarize
from g34_design import ARMS
from g34_eval import POLICIES, STREAM, collect, read


def one(path, hero, start):
    g = episode(path, hero, start, 18)
    group = g.pop("practice")
    if g != collect(path, hero, start, STREAM)[1]:
        raise ValueError("replaying changed the encounter")
    fights = [
        dict(summarize(b, group[k]), factual=int(b["cleared"]))
        for k, b in g["bosses"].items()
        if b["room"] == "boss" and b["act"] <= 2
    ]
    if sorted(f["act"] for f in fights) != [1, 2]:
        raise ValueError("missing boss")
    return {
        "ending_size": len(g["deck"]),
        "floor": g["floor"],
        "bosses": sorted(fights, key=lambda f: f["act"]),
    }


def inspect(arm, report, workers, *, reader=read, policies=POLICIES):
    path = policies[arm]
    model = identity(path)
    if model != report["locks"][arm]["model"]:
        raise ValueError("wrong export")
    rows = reader("pre" if arm == "win" and report["win_equal_pre"] else arm)
    data = {"model": model}
    with ThreadPoolExecutor(workers) as pool:
        for h in HEROES:
            cases = []
            for row in rows[h]:
                if not row["reached2boss"]:
                    continue
                start = row["opening"]
                game = one(path, h, start)
                if (game["floor"], game["ending_size"]) != (row["floor"], row["size"]):
                    raise ValueError("wrong replay")
                runs = list(pool.map(rerun, [(path, h, start, n) for n in REPEATS]))
                game.update(
                    retries=len(runs),
                    act1=sum(x["acts"] >= 1 for x in runs),
                    act2=sum(x["acts"] >= 2 for x in runs),
                    won=sum(x["won"] for x in runs),
                )
                cases.append(game)
            if len(cases) != round(
                report["cells"][arm][h]["means"]["reached2boss"] * len(rows[h])
            ):
                raise ValueError("incomplete audit")
            data[h] = cases
    return data


if __name__ == "__main__":
    report = json.loads(Path("results/graph34.json").read_text())
    data = {k: inspect(k, report, int(sys.argv[1])) for k in ARMS}
    Path("results/graph34-cases.json").write_text(encode(data) + "\n")
