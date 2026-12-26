"""Pair each legal action with two independent continuation streams."""

import json
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import encode
from g49_bank import BANK, BASE, actor, bank, summary
from g49_bank import lock as bank_lock
from g49_branch import BIN
from joyrm.hard35 import damage
from joyrm.settled30 import credit, evaluate, scalar, window
from v8_collect import digest
from v9_data import decode

FIRST = {"train": 512, "panel": 128}


def cohort(key, row):
    if row[5]:
        return None
    early = row[0] - BANK[key][0] < FIRST[key]
    if early or any(f[1] > 1 for f in row[4]):
        return key, row, int(early)
    return None


def jobs(key):
    return [task for r in bank(key) if (task := cohort(key, r)) is not None]


def path(job):
    key, (s, h, *_), _ = job
    return BASE / key / f"{h}-{s}.json"


def lock(key):
    return {
        "bank": bank_lock(),
        "starts": digest(BASE / (key + ".jsonl")),
        "engine": digest(BIN),
        "files": {
            k: digest(Path(k))
            for k in (
                "g49_data.py",
                "g49_branch.py",
                "g48_branch.py",
                "joyrm/hard35.py",
                "joyrm/settled30.py",
                "v9_data.py",
            )
        },
    }


def labels(g, forks, states):
    table = {}
    edges = {m[0]: m[4] for m in g["kg"]}
    order = sorted(states, key=lambda x: x["index"])
    positions = {
        chunk["fork"][0]: j for j, chunk in enumerate(forks) if chunk["fork"][2] == 0
    }
    for r in sorted(order, key=lambda row: positions[row["index"]]):
        i = r["index"]
        n = r["n_classes"]
        chunk = forks[: 1 + 2 * n]
        del forks[: 1 + 2 * n]
        if len(chunk) != 1 + 2 * n:
            raise ValueError("incomplete branch")
        first = chunk[0]
        _, act, _, _, _, room = first["fork"]
        if [v["fork"] for v in chunk] != [[i, act, 0, r["a"], n, room]] + [
            [i, act, t, a, n, room] for t in (1, 2) for a in range(n)
        ]:
            raise ValueError("unmatched action")
        if any(g[k] != first[k] for k in ("bosses", "floor", "won", "deck")):
            raise ValueError("mismatched factual outcome")
        if any("cap" in x for x in chunk):
            raise ValueError("censored")
        vals = []
        for x in chunk[1:]:
            v = evaluate(x, full=True)
            q = [v["won"], v["joy"], v["cleared"], v["acts"]]
            if room is not None:
                b = x["bosses"][str(room)]
                q.extend(
                    [
                        int(b["cleared"]),
                        scalar(credit(b, limit=window(b, True))[0]),
                        damage(b),
                    ]
                )
            vals.append(q)
        if (r["dtype"] == 10) != (room is None):
            raise ValueError("incorrect phase")
        table[i] = {
            "kind": r["dtype"],
            "edge": edges[i] if room is None else None,
            "returns": [vals[:n], vals[n:]],
            "act": act,
            "room": None if room is None else g["bosses"][str(room)]["room"],
            "actual": r["a"],
        }
    if forks:
        raise ValueError("missing state")
    return table


def collect(job):
    _key, (s, h, *expected), early = job
    dst = path(job)
    z = dst.with_suffix(".z")
    if dst.exists():
        old = json.loads(dst.read_text())
        if old["digest"] != digest(z):
            raise ValueError("token mismatch")
        return len(old["menus"])
    with TemporaryDirectory(dir=dst.parent) as tmp:
        raw = Path(tmp) / "rows"
        cmd, env = actor(h, s, "sweep", raw, BIN)
        env["SPIRE_GROUP48"] = str(early)
        g, *forks = map(
            json.loads, subprocess.check_output(cmd, env=env, timeout=240).splitlines()
        )
        if summary(g) != expected:
            raise ValueError("different prefix")
        items = labels(g, forks, decode(raw))
        if not early and any(y["act"] == 1 for y in items.values()):
            raise ValueError("selection on later survival")
        z.write_bytes(zlib.compress(raw.read_bytes(), 1))
        meta = {
            "menus": items,
            "digest": digest(z),
            "opening": s,
            "hero": h,
            "early": early,
        }
        rec = Path(tmp) / "meta"
        rec.write_text(encode(meta))
        rec.replace(dst)
    return len(items)


def run(key, n):
    folder = BASE / key
    folder.mkdir(exist_ok=True, parents=True)
    src = folder / "source.json"
    check = lock(key)
    if src.exists() and json.loads(src.read_text()) != check:
        raise ValueError("source changed")
    src.write_text(encode(check))
    todo = jobs(key)
    total = 0
    with ProcessPoolExecutor(n) as pool:
        for j, count in enumerate(pool.map(collect, todo), 1):
            total += count
            if j % 100 == 0 or j == len(todo):
                print(key, j, len(todo), total, flush=True)
    if lock(key) != check:
        raise ValueError("source changed")
    (folder / "complete.json").write_text(
        encode({str(path(t)): digest(path(t)) for t in todo})
    )


if __name__ == "__main__":
    for key in sys.argv[2:]:
        run(key, int(sys.argv[1]))
