"""Select early public menus without looking at rewards, names or chosen actions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from compass_data import extension
from orbit_balance import DEST, STARTS
from reprise_expand import PILOT
from tempo_data import paths
from tempo_trial import actors as warm
from v9_collect import ACTOR, ROLES, collect, digest, read

ROOT = Path("runs/pivot")
EXTRA = ROOT / "opening"
QUOTA = 24
FLOOR = 10


def plan(used, candidates, quota=QUOTA):
    """One per opening. Prioritize types with few distinct early contexts."""
    seen = defaultdict(set)

    def include(key, options):
        seed, _, act, floor = key
        if act == 1 and floor <= FLOOR:
            for t in options:
                seen[t].add(seed)

    def counts():
        return [sum(len(v) >= k for v in seen.values()) for k in range(1, 6)]

    def gain(key):
        seed, index, _, floor = key
        rarity = Counter(
            len(seen.get(t, ())) for t in candidates[key] if seed not in seen.get(t, ())
        )
        return (*[rarity[n] for n in range(5)], -floor, -seed, -index)

    for key, options in used.items():
        include(key, options)
    before = counts()
    chosen = {}
    for _ in range(quota):
        keys = [
            k
            for k, v in candidates.items()
            if k[2] == 1
            and 0 < k[3] <= FLOOR
            and k[0] not in chosen
            and k not in used
            and v
        ]
        if not keys:
            raise ValueError("not enough early openings")
        key = max(keys, key=gain)
        chosen[key[0]] = key[1]
        include(key, candidates[key])
    return chosen, {"before": before, "after": counts(), "openings": len(chosen)}


def schedule():
    used = {k: {} for k in ROLES}
    candidates = {k: {} for k in ROLES}
    mains = {}

    def add(role, seed, path):
        game, *rows = read(path)
        positions = {r["fork"][0] for r in rows}
        if seed in STARTS:
            old = mains.setdefault((role, seed), game)
            if old != game:
                raise ValueError("prefix mismatch")
        for act, floor, offers, _, i in game["picks"]:
            if len(offers) < 2:
                continue
            key = (seed, i, act, floor)
            opts = {t for kind, t in offers if kind == 17}
            if i in positions:
                if key in used[role]:
                    raise ValueError("duplicate training intervention")
                used[role][key] = opts
            elif seed in STARTS:
                candidates[role][key] = opts

    for _, k, s, p in paths():
        add(k, s, p)
    for k, s, _, p in extension():
        add(k, s, p)
    for d in (PILOT / "new", PILOT / "extra", DEST):
        for p in sorted(d.glob("*.gz")):
            k, s = p.stem.split("-")
            add(k, int(s), p)
    if sum(map(len, used.values())) != 307 or len(mains) != len(STARTS) * 2:
        raise ValueError("wrong source panel")
    roots, report = {}, {}
    for role in ROLES:
        chosen, report[role] = plan(used[role], candidates[role])
        roots.update({f"{role}-{s}": i for s, i in chosen.items()})
    return roots, report, mains


def verify(roots, mains):
    if (
        json.loads((EXTRA / "config.json").read_text())
        != ["sweep", digest(ACTOR), *map(digest, warm("collect")), list(STARTS)]
        or json.loads((EXTRA / "roots.json").read_text()) != roots
        or {p.stem for p in EXTRA.glob("*.gz")} != set(roots)
    ):
        raise ValueError("stale early collection")
    counts = {k: Counter() for k in ROLES}
    for key, i in sorted(roots.items()):
        k, s = key.split("-")
        main, *branches = read(EXTRA / (key + ".gz"))
        ((floor, offers),) = [
            (floor, opts)
            for act, floor, opts, _, j in main["picks"]
            if act == 1 and floor <= FLOOR and j == i
        ]
        n = len(offers)
        if (
            main != mains[k, int(s)]
            or n < 2
            or sorted(b["fork"] for b in branches)
            != [[i, 1, 0, j, n] for j in range(n)]
        ):
            raise ValueError("incomplete action set")
        counts[k].update(menus=1, options=n, floor_sum=floor)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=5)
    roots, coverage, mains = schedule()
    print("plan", coverage, flush=True)
    files = warm("collect")
    collect(
        EXTRA,
        files[:2],
        STARTS,
        "sweep",
        parser.parse_args().jobs,
        roots=roots,
        sparse=True,
        draft=files[2],
    )
    print("verified", verify(roots, mains), flush=True)
