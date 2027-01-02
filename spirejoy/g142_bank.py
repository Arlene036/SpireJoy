"""Four more paired continuations per action at every complete training draft."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import g140_bank as bank
from g26_eval import encode
from g53_screen import execute
from g55_bank import offset
from g131_open import guard, save
from v8_collect import digest


def repeat(job):

    (part, h, s, act, sha), j, old = job
    if part != "train":
        raise ValueError("unexpected train case")
    c, e = bank.prev.settings("guard", h, s, False)
    e.update(
        SPIRE_STREAM=str(bank.census.STREAM if sha else bank.STREAM), SPIRE_TRAIL54="1"
    )
    if sha:
        path = bank.census.path((part, h, s))
        if digest(path) != sha:
            raise ValueError("changed start")
        g = bank.read(path)["game"]
    else:
        g = json.loads(execute(c, e).stdout)
    trace = g["trace54"]
    kind, _, n = trace[j]
    idx = offset(g, j, kind != 10)
    probe = next((p for p in g["probes51"] if p[0] == j), None)
    if kind != 10:
        raise ValueError("not a draft")
    with patch.object(bank.fork.fork, "REPS", 8):
        menu, arms = bank.fork.sweep(c, e, trace[:j], kind, n, idx, g, probe)
    if menu["act"] != act or len(arms) != 8 * n:
        raise ValueError("missing arm")
    if menu["caps"]:
        raise ValueError("invalid sweep")

    if menu["values"][:4] != old:
        raise ValueError("could not reproduce streams")
    return menu["values"][4:]


ROOT = Path("runs/g142/train")
INDEX = ROOT / "index.json"


def source():
    return {
        "files": {
            str(f): digest(Path(f)) for f in ("g142_bank.py", bank.mark("train"))
        },
        "parent": bank.source("train"),
    }


def jobs():
    index = json.loads(bank.mark("train").read_text())
    if index["source"] != bank.source("train"):
        raise ValueError("source drift")
    for job, sha in zip(bank.jobs("train"), index["hashes"], strict=True):
        p = bank.path(job)
        if digest(p) != sha:
            raise ValueError("menu drift")
        for m in bank.read(p)["menus"]:
            if m["role"] == "draft":
                yield (job, m["index"], m["values"])


def path(job):
    (p, h, s, a, _), j, _ = job
    return ROOT / f"{p}-{h}-{s}-{j}-{a}.z"


def one(job):
    p = path(job)
    if not p.exists():
        try:
            vals = repeat(job)
        except KeyError as e:
            tb = e.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            if not (
                tb.tb_frame.f_code.co_filename.endswith("joyrm/post127.py")
                and str(e.args[0]).isdigit()
            ):
                raise
            vals = None
        except ValueError as e:
            if str(e) != "invalid sweep":
                raise
            vals = None
        save(p, {"job": job[0], "j": job[1], "values": vals})
    v = bank.read(p)
    if tuple(v["job"]) != job[0] or v["j"] != job[1]:
        raise ValueError("cache mismatch")
    return digest(p), len(job[2][0]) * 4 if v["values"] else 0


def main(workers):
    meta = source()
    guard(ROOT, meta)
    todo = list(jobs())
    if len(todo) != 1061 or len(set(map(path, todo))) != len(todo):
        raise ValueError("wrong panel")
    hashes = []
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(one, todo):
            hashes.append(result)
            if len(hashes) % 50 == 0:
                print(len(hashes), sum(n for _, n in hashes), flush=True)
    if source() != meta:
        raise ValueError("inputs changed")
    INDEX.write_text(encode({"source": meta, "hashes": hashes}) + "\n")
    print(len(hashes), sum(n for _, n in hashes), sum(n == 0 for _, n in hashes))


if __name__ == "__main__":
    main(int(sys.argv[1]))
