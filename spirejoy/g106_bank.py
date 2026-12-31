"""An immutable search teacher with no run resets in the validation split."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g81_reach import OUT, read
from g97_play import PARENT
from g105_play import settings, stamp
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g106")
TEST = [v + i for v in (260100000, 260300000, 260500000, 260700000) for i in range(250)]
ARCHIVE = BASE / "train_bank.jsonl"
HOLD = BASE / "valid_bank.jsonl"


def teacher(hero, start, stream, cut):
    c, e = settings("stock", hero, start, False)
    c[1], c[2], c[-1] = [PARENT / "step128" / x.name for x in (c[1], c[2], c[-1])]
    e.update(
        SPIRE_RELATION=str(PARENT / "step128" / "edges.json"),
        SPIRE_STREAM=str(stream),
        SPIRE_TRAIL54="1",
        SPIRE_PREFIX62=encode(cut),
    )
    return c, e


def schedule(valid):
    jobs = []
    for i in range(320 if valid else 384):
        for t, h in enumerate(HEROES):
            s = (259300000 if valid else 259100000) + 2 * i + t
            jobs.append((h, s, 106000000 + s % 1000000, []))
    if not valid:
        for i, r in enumerate(read()):
            a = r["best"]
            pos = next(
                (
                    j
                    for j, act, _, idx, room in a["gates"]
                    if act == 2 and room and idx is not None
                ),
                None,
            )
            if pos is None:
                continue
            for j in range(4):
                jobs.append(
                    (r["hero"], r["opening"], 106500000 + i * 4 + j, a["actions"][:pos])
                )
    if len({v[2] for v in jobs}) != len(jobs) or set(TEST) & {v[1] for v in jobs}:
        raise ValueError("overlap")
    return jobs


def source(valid):
    c, e = teacher("Silent", 0, 1, [])
    paths = [
        *c[:3],
        c[-1],
        e["SPIRE_RELATION"],
        e["SPIRE_NAV53"],
        OUT,
        __file__,
        "GRAPH106_PLAN.md",
        "v9_data.py",
        "g105_play.py",
    ]
    return {
        "valid": valid,
        "teacher": {str(p): digest(Path(p)) for p in paths},
        "sampler": {k: v for k, v in e.items() if k.startswith("SPIRE_")},
        "support": stamp("stock")["code"],
    }


def target(stream):
    return BASE / "menus" / f"{stream}.bin"


def generate(q):
    hero, s, stream, cut = q
    c, e = teacher(*q)
    p = target(stream)
    tmp = p.with_suffix(".tmp")
    c[5:7] = ["trace-cal", tmp]
    g = json.loads(execute(c, e).stdout)
    if (
        g["trace54"][: len(cut)] != cut
        or g["restart62"] != len(cut)
        or g["practice"]
        or g["retry"]
        or len(g["trace54"]) != g["end"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("invalid state")
    probes = {x[0]: x for x in g["probes51"]}
    tags = []
    for r in decode(tmp):
        if not r["is_combat"] or r["n_classes"] < 2:
            continue
        i = r["index"]
        _, idx, _, dt, act, vals, chosen, best = probes.pop(i)
        b = g["bosses"][str(idx)]
        if (
            i < len(cut)
            or b["act"] != act
            or dt != r["dtype"]
            or chosen is not None
            or best is not None
            or len(vals) != 3
            or any(len(x) != r["n_classes"] for x in vals)
        ):
            raise ValueError("uncertain teacher")
        tags.append([i, act, b["room"], int(b["cleared"]), idx])
    if probes or not tags:
        raise ValueError("missing state")
    tmp.replace(p)
    return {
        "hero": hero,
        "opening": s,
        "stream": stream,
        "cut": len(cut),
        "tags": tags,
        "data": digest(p),
        "won": g["won"],
        "cap": "cap" in g,
        "acts": max(x[1] for x in tags),
        "steps": g["end"],
    }


def manifest(valid, workers=None):
    path = HOLD if valid else ARCHIVE
    partial = path.with_suffix(".partial")
    jobs = schedule(valid)
    expected = source(valid)
    if not path.exists() and workers is not None:
        (BASE / "menus").mkdir(parents=True, exist_ok=True)
        if not partial.exists():
            partial.write_text(encode(expected) + "\n")
        rows = list(map(json.loads, partial.read_text().splitlines()))
        if rows[0] != expected:
            raise ValueError("different input")
        with partial.open("a") as f, ThreadPoolExecutor(workers) as pool:
            for j, r in enumerate(pool.map(generate, jobs[len(rows) - 1 :]), len(rows)):
                print(encode(r), file=f, flush=True)
                if j % 100 == 0:
                    print(j, len(jobs), flush=True)
        partial.replace(path)
    header, *rows = map(json.loads, path.read_text().splitlines())
    if header != expected:
        raise ValueError("different simulation")
    for r, (h, s, t, a) in zip(rows, jobs, strict=True):
        if (r["hero"], r["opening"], r["stream"], r["cut"]) != (
            h,
            s,
            t,
            len(a),
        ) or digest(target(t)) != r["data"]:
            raise ValueError("changed archive")
    return rows


if __name__ == "__main__":
    if sys.argv[1] not in ("train", "valid"):
        raise ValueError("bad split")
    print(len(manifest(sys.argv[1] == "valid", int(sys.argv[2]))))
