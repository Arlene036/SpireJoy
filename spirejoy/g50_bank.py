"""Generate complete offline training paths with recorded same-turn trials."""

import json
import subprocess
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import HEROES, encode
from g49_bank import actor, summary
from g49_play import model
from g50_search import BIN
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g50")
SPLIT = {"train": (140100000, 768), "panel": (140200000, 128)}
TEST = [s + i for s in (140300000, 140520000, 140710000, 140910000) for i in range(250)]
CFG = "2,18,125"


def tasks(k):
    s, n = SPLIT[k]
    return [(k, h, s + i) for i in range(n) for h in HEROES]


def path(t):
    k, h, s = t
    return BASE / k / f"{h}-{s}.json"


def stamp():
    return {
        "parent": model("ref49"),
        "runner": digest(BIN),
        "code": {
            p: digest(Path(p))
            for p in (
                "GRAPH50_PLAN.md",
                "g50_bank.py",
                "g50_search.py",
                "g49_bank.py",
                "joyrm/settled30.py",
                "v9_score.py",
            )
        },
        "config": CFG,
    }


def check(g, rows):
    if len(rows) != g["end"]:
        raise ValueError("incomplete trace")
    used = set()
    for idx, fight, act, plan, scores, _ in g["probes50"]:
        r = rows[idx]
        if len(scores) != r["n_classes"] or not plan or scores[plan[0]] != max(scores):
            raise ValueError("missing or misranked action")
        if g["bosses"][str(fight)]["act"] != act:
            raise ValueError("wrong combat")
        for pos, a in enumerate(plan, idx):
            if pos in used or rows[pos]["a"] != a or not rows[pos]["is_combat"]:
                raise ValueError("replay mismatch")
            used.add(pos)
    if used != {r["index"] for r in rows if r["is_combat"]}:
        raise ValueError("missing sequence")


def collect(task):
    _, h, s = task
    p = path(task)
    z = p.with_suffix(".z")
    if p.exists():
        row = json.loads(p.read_text())
        if (row["hero"], row["opening"], row["digest"]) != (h, s, digest(z)):
            raise ValueError("stale trajectory")
        return row
    with TemporaryDirectory(dir=p.parent) as tmp:
        raw = Path(tmp) / "rows"
        cmd, env = actor(h, s, "trace-cal", raw, BIN)
        env["SPIRE_PROPOSE50"] = CFG
        g = json.loads(subprocess.check_output(cmd, env=env, timeout=150))
        rows = list(decode(raw))
        check(g, rows)
        v = evaluate(g, full=True)
        z.write_bytes(zlib.compress(raw.read_bytes(), 1))
        row = {
            "opening": s,
            "hero": h,
            "summary": summary(g),
            "digest": digest(z),
            "result": v,
            "plans": g["probes50"],
            "tape": [r["a"] for r in rows],
            "edge": {n: e for n, _, _, _, e, _ in g["kg"]},
            "log": digest_bytes(g),
        }
        q = Path(tmp) / "tmp.json"
        q.write_text(encode(row))
        q.replace(p)
    return row


def digest_bytes(g):
    from hashlib import sha256

    return sha256(
        encode([g["bosses"], g["deck"], g["picks"], g["floor"], g["won"]]).encode()
    ).hexdigest()


def counts(rows):
    d = {h: Counter() for h in HEROES}
    for r in rows:
        floor, win, fights, cap = r["summary"]
        x = d[r["hero"]]
        x.update(
            n=1,
            won=win,
            act1=int(any(f[1] == 2 for f in fights)),
            act2=int(any(f[1] == 3 for f in fights)),
            cap=cap,
            turns=len(r["plans"]),
            options=sum(len(p[4]) for p in r["plans"]),
            floor=floor,
            joy=r["result"]["joy"],
        )
    return d


def run(tag, workers):
    folder = BASE / tag
    folder.mkdir(exist_ok=True, parents=True)
    marker = folder / "source.json"
    src = stamp()
    if marker.exists() and json.loads(marker.read_text()) != src:
        raise ValueError("stale bank")
    marker.write_text(encode(src))
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(collect, tasks(tag)):
            rows.append(r)
            if len(rows) % 256 == 0:
                print(tag, len(rows), counts(rows), flush=True)
    if src != stamp():
        raise ValueError("bank changed")
    (folder / "complete.json").write_text(
        encode({str(path(t)): digest(path(t)) for t in tasks(tag)})
    )


if __name__ == "__main__":
    for k in sys.argv[2:]:
        run(k, int(sys.argv[1]))
