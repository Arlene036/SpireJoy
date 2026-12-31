"""Use paired earlier and later decision points from the same self-play histories."""

from collections import Counter
from random import Random

from g26_eval import HEROES
from g81_reach import read
from g87_schedule import curriculum

START = 251900000
NEW = ("ordinary", "full", "finish")
TEST = [s + i for s in (252100000, 252300000, 252500000, 252700000) for i in range(250)]


def decisions(path, act, room):
    gates = path["gates"]
    actions = path["actions"]
    for i, (j, a, _, fight, name) in enumerate(gates):
        if a != act or fight is None or name != room:
            continue
        end = gates[i + 1][0] if i + 1 < len(gates) else len(actions)
        return [
            k for k in range(j, end) if actions[k][0] in (1, 2) and actions[k][2] > 1
        ]
    return []


def select(rows, groups, h):
    paths = {r["opening"]: r["best"] for r in rows if r["hero"] == h}
    rng = Random(102007)
    ids = list(paths)
    rng.shuffle(ids)
    clear = {
        t: {x[1] for x in b if x[0] == h and x[2] in ("early", "middle", "late")}
        for t, b in enumerate(groups)
    }
    result = {}
    for act, room in [(2, "elite"), (1, "boss")]:
        candidates = [
            s
            for s in ids
            if decisions(paths[s], act, room) and decisions(paths[s], act, "monster")
        ]
        if act == 1:
            candidates = [s for s in candidates if s not in result[2]]
        for _ in range(1000):
            rng.shuffle(candidates)
            if len(candidates) >= len(groups) and all(
                s not in clear[i] for i, s in enumerate(candidates[: len(groups)])
            ):
                break
        else:
            raise ValueError("cannot match the combat histories")
        result[act] = candidates[: len(groups)]
    late = [s for s in ids if decisions(paths[s], 3, "boss")]
    used = Counter()
    slots = []
    for i in range(len(groups)):
        options = [s for s in late if s not in clear[i] and s != result[1][i]]
        s = min(options, key=lambda s: used[s])
        menu = decisions(paths[s], 3, "boss")
        slots.append((s, menu[used[s] % len(menu)]))
        used[s] += 1
    return result, slots, paths


def schedule(k):
    if k not in NEW:
        raise ValueError(k)
    plan = curriculum()
    groups = plan[104:]
    rows = read()
    if len(groups) != 24:
        raise ValueError("incorrect length")
    for h in HEROES:
        result, slots, paths = select(rows, groups, h)
        for i, b in enumerate(groups):
            for j, x in enumerate(b):
                if x[0] != h:
                    continue
                if not x[3]:
                    x[1] = START + 16 * i + j
                elif x[2] in ("lead1", "lead2"):
                    a = int(x[2][-1])
                    if a == 2 and k == "finish":
                        s, at = slots[i]
                    else:
                        room = (
                            "monster"
                            if k == "ordinary"
                            else ("boss" if a == 1 else "elite")
                        )
                        s = result[a][i]
                        at = decisions(paths[s], a, room)[0]
                    x[1], x[3] = s, paths[s]["actions"][:at]
    starts = [s for b in groups for _, s, *_ in b]
    if set(TEST).intersection(starts) or any(
        len({(x[0], x[1], len(x[3])) for x in b}) != 16 for b in groups
    ):
        raise ValueError("overlap")
    return plan


if __name__ == "__main__":
    for k in NEW:
        for h in HEROES:
            plan = schedule(k)
            print(
                k,
                h,
                [
                    len(
                        {
                            x[1]
                            for b in plan[104:]
                            for x in b
                            if x[0] == h and x[2] == tag
                        }
                    )
                    for tag in ("lead1", "lead2")
                ],
            )
