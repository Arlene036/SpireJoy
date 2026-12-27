"""Deterministic, opening-balanced restarts. The replay trace ends before any trained action."""

from collections import defaultdict
from hashlib import sha256

from g26_eval import HEROES, encode
from g62_expand import begin, bosses
from g62_front import original, verify
from g62_policy import FRESH, REGIMES, STEPS
from g62_widen import data


def buckets(source, more, front):
    pools = defaultdict(lambda: defaultdict(list))

    def add(r, k, cut):
        if not 0 < cut < len(r["actions"]):
            raise ValueError("no suffix")
        seq = r["actions"][:cut]
        bank = pools[r["hero"], k][r["opening"]]
        if seq not in bank:
            bank.append(seq)

    for r in source:
        if r.get("act", 0) >= 2:
            add(r, "second", begin(r, 2))
        if r.get("act", 0) >= 3:
            add(r, "third", begin(r, 3))
    for r in source + more:
        b = bosses(r)
        if b:
            add(r, "boss", b[0])
        if len(b) == 2:
            add(r, "final", b[1])
        if r["won"]:
            if len(b) != 2:
                raise ValueError("bad finish")
            add(r, "entry", b[1])
            add(r, "inside", (b[1] + len(r["actions"])) // 2)
    for r in front:
        if r["won"]:
            start = r["start"]
            add(r, "entry", start)
            add(r, "inside", (start + len(r["actions"])) // 2)
    return pools


def get():
    source = original()
    wide, last = data()
    return buckets(source, wide, verify(source) + last)


def choose(pools, h, k, n):
    choices = pools.get((h, k))
    if not choices:
        raise ValueError("empty stratum")
    openings = sorted(choices)
    s = openings[n % len(openings)]
    a = choices[s]
    return s, a[n // len(openings) % len(a)]


def schedule(pools):
    result = []
    for i in range(STEPS):
        batch = []
        for h in HEROES:
            special = ("inside", "entry", "final", "final")[i % 4]
            if (h, "inside") not in pools:
                special = "final"
                rank = i
            else:
                rank = (i // 4) * 2 + i % 4 - 2 if special == "final" else i // 4
            picks = [(special, rank), ("boss", i), ("third", i), ("second", i)]
            for j in range(8):
                if j < 4:
                    key, n = picks[j]
                    s, prefix = choose(pools, h, key, n)
                else:
                    key = "new"
                    s, prefix = FRESH + i * 4 + j - 4, []
                fork = {0: "1,2", 2: "10", 4: "1,2", 6: "10"}.get(j)
                batch.append((h, s, key, prefix, fork))
        result.append(batch)
    return result


def stamp(plan):
    return sha256(encode(plan).encode()).hexdigest()


def tasks(arm, folder, plan, i):
    if arm not in REGIMES or not 0 <= i < STEPS:
        raise ValueError(arm)
    return [
        (
            folder,
            h,
            s,
            10000 + i * 32 + 2 * j + stream,
            [] if arm in ("open", "pure") else prefix,
            fork if stream == 0 else None,
            k,
        )
        for j, (h, s, k, prefix, fork) in enumerate(plan[i])
        for stream in (0, 1)
    ]
