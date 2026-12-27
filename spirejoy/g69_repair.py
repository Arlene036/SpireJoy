"""Training-only search for viable combat prefixes. No repaired action is a target."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import encode
from g53_screen import execute
from g62_expand import bosses
from g68_play import ARMS, configured, folder
from g69_bank import BANK, BASE, header
from v8_collect import digest

DEST = BASE / "repair"
LIMIT = 96


def branch(r, seq, t):
    h, s = r["hero"], r["opening"]
    cmd, env = configured(
        folder(ARMS["base" if t % 2 else "full"]),
        h,
        s,
        691000 + t,
        "robust",
        ("unit", "fight", "low")[t % 3],
    )
    env.update(SPIRE_PREFIX62=encode(seq), SPIRE_TRAIL54="1")
    g = json.loads(execute(cmd, env).stdout)
    if (
        g["retry"]
        or g["practice"]
        or g["trace54"][: len(seq)] != seq
        or g["end"] != len(g["trace54"])
        or g["restart62"] != len(seq)
        or ("cap" in g and (g["won"] or g["cap"][0] != "turns"))
    ):
        raise ValueError("bad suffix")
    stage = [x for x in g["gates54"] if x[1] == 3 and x[4] == "boss"]
    if not stage or (
        g["won"]
        and (
            len(stage) != 2 or not all(g["bosses"][str(x[3])]["cleared"] for x in stage)
        )
    ):
        raise ValueError("invalid ending")
    # Search tie-breaker only, never part of J, W or gradient weighting.
    damage = sum(
        min(10000, max(0, e[2] - max(0, e[3])))
        for _, (_, _, _, e) in g["bosses"][str(stage[-1][3])]["events"]
        if e[0] == "hit"
    )
    return {
        "hero": h,
        "opening": s,
        "act": 3,
        "gates": g["gates54"],
        "actions": g["trace54"],
        "won": int(g["won"]),
        "floor": g["floor"],
        "cap": int("cap" in g),
        "damage": damage,
    }


def key(x):
    return x["won"], len(bosses(x)), x.get("damage", -1)


def repair(r):
    path = DEST / f"{r['hero']}-{r['opening']}.json"
    meta = {
        "parent": header(),
        "code": digest(Path(__file__)),
        "row": encode(r["attempts"]),
    }
    if path.exists():
        data = json.loads(path.read_text())
        if data["source"] != meta:
            raise ValueError("different exploration inputs")
        return data["row"]
    archive = [r]
    attempts = []
    for t in range(LIMIT):
        root = archive[0 if t % 4 else (t // 4) % len(archive)]
        start = bosses(root)[-1]
        length = len(root["actions"]) - start
        if length < 1:
            raise ValueError("no boss actions")
        depth = (0, 1, 2, 1, 3, 2, 0, 2)[t % 8]
        cut = start + length * depth // 4
        if t % 9 == 8:
            cut = bosses(root)[0]
        v = branch(root, root["actions"][:cut], t)
        attempts.append([cut, len(bosses(v)), v["damage"], v["won"], v["cap"]])
        if not v["cap"] and all(y["actions"] != v["actions"] for y in archive):
            archive.insert(0, v)
            archive.sort(key=key, reverse=True)
            del archive[5:]
        if v["won"]:
            break
    best = dict(archive[0], repairs=attempts)
    tmp = path.with_suffix(".part")
    tmp.write_text(encode({"source": meta, "row": best}))
    tmp.replace(path)
    return best


def run(n):
    DEST.mkdir(exist_ok=True)
    path = BANK if BANK.exists() else BANK.with_suffix(".part")
    with path.open() as f:
        if json.loads(next(f)) != header():
            raise ValueError("bank changed")
        rows = [json.loads(x) for x in f if x.endswith("\n")]
    jobs = [r for r in rows if bosses(r) and not r["won"]]
    print(len(rows), len(jobs), flush=True)
    with ThreadPoolExecutor(n) as pool:
        for x in pool.map(repair, jobs):
            print(
                x["hero"],
                x["opening"],
                x["won"],
                len(bosses(x)),
                x.get("damage"),
                len(x["repairs"]),
                flush=True,
            )


if __name__ == "__main__":
    run(int(sys.argv[1]))
