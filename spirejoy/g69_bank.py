"""Training only. Backtrack across and within encounters to find diverse real A10 endings."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g62_bank import BANK as OLD
from g62_bank import read as old
from g62_expand import bosses
from g63_bank import BANK as MORE
from g63_bank import read as more
from g68_play import ARMS, configured, folder, stamp
from v8_collect import digest

BASE = Path("runs/g69")
BANK = BASE / "explore.jsonl"
COUNT = 96
ATTEMPTS = 56


def roots():
    rows = old() + more()
    groups = []
    for hero in HEROES:
        group = [
            x
            for x in rows
            if x["hero"] == hero and x["act"] >= 2 and not x["cap"] and not x["won"]
        ]
        group.sort(key=lambda x: (-x["act"], -x["floor"], x["opening"]))
        groups.append(group[:COUNT])
    return [r for pair in zip(*groups, strict=True) for r in pair]


def score(r):
    return (r["won"], len(bosses(r)), r["floor"], r["gates"][-1][1])


def cut(row, t):
    gates = [i for i, _, _, battle, _ in row["gates"] if battle is not None]
    steps = row["actions"]
    # A failing fight can be unrecoverable at entry, so retain earlier contexts.
    if t % 8 in (0, 1, 2, 3):
        return gates[-1]
    if t % 8 == 4:
        return (gates[-1] + len(steps)) // 2
    return gates[-min(len(gates), {5: 2, 6: 3, 7: 5}[t % 8])]


def rollout(r):
    h, s = r["hero"], r["opening"]
    archive = [r]
    records = []
    for t in range(ATTEMPTS):
        pick = 0 if t % 8 not in (2, 3, 6) else (t // 8 + 1) % len(archive)
        anchor = archive[pick]
        prefix = anchor["actions"][: cut(anchor, t)]
        mode = ("fight", "unit", "low", "fight", "unit", "fight", "low", "route")[t % 8]
        parent = "base" if t % 3 != 1 else "full"
        cmd, env = configured(folder(ARMS[parent]), h, s, 690000 + t, "robust", mode)
        env.update(SPIRE_PREFIX62=encode(prefix), SPIRE_TRAIL54="1")
        g = json.loads(execute(cmd, env).stdout)
        if (
            g["retry"]
            or g["practice"]
            or g["trace54"][: len(prefix)] != prefix
            or g["end"] != len(g["trace54"])
            or g["restart62"] != len(prefix)
            or ("cap" in g and (g["won"] or g["cap"][0] != "turns"))
        ):
            raise ValueError("invalid exploration replay")
        game = {
            "hero": h,
            "opening": s,
            "actions": g["trace54"],
            "gates": g["gates54"],
            "floor": g["floor"],
            "won": int(g["won"]),
            "cap": int("cap" in g),
            "act": max(a[1] for a in g["gates54"]),
        }
        records.append(
            [len(prefix), g["floor"], len(bosses(game)), game["won"], game["cap"]]
        )
        if game["won"] and (
            len(bosses(game)) != 2
            or sum(
                b["act"] == 3 and b["room"] == "boss" and b["cleared"]
                for b in g["bosses"].values()
            )
            != 2
        ):
            raise ValueError("incomplete finish")
        # Keep one incumbent and several alternate paths. Ties favor new routes.
        if not game["cap"] and all(x["actions"] != game["actions"] for x in archive):
            archive.insert(1, game)
            archive.sort(key=score, reverse=True)
            del archive[6:]
        if game["won"]:
            break
    return dict(archive[0], initial=score(r), attempts=records)


def header():
    return {
        "code": digest(Path(__file__)),
        "inputs": [digest(OLD), digest(MORE)],
        "actors": {k: stamp(k) for k in ("base", "full")},
    }


def run(n=0):
    jobs = roots()
    meta = header()
    tmp = BANK.with_suffix(".part")
    f = BANK if BANK.exists() else tmp
    rows = []
    if f.exists():
        with f.open() as fp:
            if next(fp).strip() != encode(meta):
                raise ValueError("bank source changed")
            rows = list(map(json.loads, fp))
    if not BANK.exists() and n:
        with ThreadPoolExecutor(n) as pool, tmp.open("a") as fp:
            if not fp.tell():
                print(encode(meta), file=fp, flush=True)
            for x in pool.map(rollout, jobs[len(rows) :]):
                print(encode(x), file=fp, flush=True)
                rows.append(x)
                if len(rows) % 8 == 0:
                    print(
                        len(rows),
                        [
                            (
                                sum(
                                    len(bosses(r)) == 2 for r in rows if r["hero"] == h
                                ),
                                sum(r["won"] for r in rows if r["hero"] == h),
                            )
                            for h in HEROES
                        ],
                        flush=True,
                    )
        tmp.replace(BANK)
    if [(r["hero"], r["opening"]) for r in rows] != [
        (r["hero"], r["opening"]) for r in jobs
    ]:
        raise ValueError("incomplete or misaligned bank")
    return rows


if __name__ == "__main__":
    BASE.mkdir(parents=True, exist_ok=True)
    run(int(sys.argv[1]))
