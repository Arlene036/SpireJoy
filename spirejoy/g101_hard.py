"""Exploratory elite and boss panel after finding a ceiling on early monster hands."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g100_bank as bank
import g101_intervention as test
from g26_eval import HEROES, encode
from g53_screen import execute
from g100_fresh import load
from g101_play import BASE, TEST
from v8_collect import digest

FOLDER = BASE / "hard"
INDEX = FOLDER / "hold.jsonl"
SIZE = 32
BEGIN = 248500000


def opening(arg):
    hero, s, room = arg
    c, e = bank.settings("cold", hero, s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_STREAM=str(101000001 + s - BEGIN))
    g = json.loads(execute(c, e).stdout)
    if g["practice"] or g["retry"] or g["restart62"] or len(g["trace54"]) != g["end"]:
        raise ValueError("invalid entry")
    for i, (j, a, _, _, kind) in enumerate(g["gates54"]):
        if a != 1 or kind != room:
            continue
        end = g["gates54"][i + 1][0] if i + 1 < len(g["gates54"]) else g["end"]
        pos = [
            k
            for k in range(j, end)
            if g["trace54"][k][0] in (1, 2) and g["trace54"][k][2] > 1
        ]
        return ["hard", hero, s, 1, 1, g["trace54"][: pos[0]]] if pos else None
    return None


def generate(n):
    root = Path(__file__)
    meta = {"code": digest(root), "base": bank.lock()}
    if not INDEX.exists():
        items = []
        with ThreadPoolExecutor(n) as pool:
            for h, hero in enumerate(HEROES):
                for i, room in enumerate(("elite", "boss")):
                    first = BEGIN + 10000 * (h * 2 + i)
                    found = []
                    for k in range(first, first + 10000, 16):
                        found.extend(
                            t
                            for t in pool.map(
                                opening, [(hero, s, room) for s in range(k, k + 16)]
                            )
                            if t
                        )
                        if len(found) >= SIZE:
                            break
                    if len(found) < SIZE:
                        raise ValueError("insufficient sample")
                    print(hero, room, k + 16 - first, flush=True)
                    items.extend(found[:SIZE])
            files = list(pool.map(bank.collect, items))
        INDEX.write_text(
            encode(meta)
            + "\n"
            + "".join(encode([j, x]) + "\n" for j, x in zip(items, files, strict=True))
        )
    header, *entries = map(json.loads, INDEX.read_text().splitlines())
    if header != meta or len(entries) != 4 * SIZE:
        raise ValueError("source drift")
    data = []
    for j, checksum in entries:
        p = bank.path(j)
        if digest(p) != checksum:
            raise ValueError("changed return")
        with np.load(p, allow_pickle=False) as z:
            r = {k: v.item() if not v.ndim else v for k, v in z.items()}
        data.append(dict(r, hero=j[1], opening=j[2], depth=1, act=1))
    order = [entry[0] for entry in entries]
    starts = {j[2] for j in order}
    if (
        len(starts) != len(entries)
        or starts & set(TEST)
        or not all(BEGIN <= s < BEGIN + 40000 for s in starts)
    ):
        raise ValueError("wrong split")
    return order, data


def describe(rows):
    ok = [r["returns"] for r in rows if r["returns"][:, :, 6].all()]
    return {
        "menus": len(rows),
        "usable": len(ok),
        "runs": sum(len(v) * v.shape[1] for v in ok),
        "next_diff": sum(int(np.ptp(v[:, :, 2].mean(0)) > 0) for v in ok),
        "next_rate": float(np.concatenate(ok, axis=1)[:, :, 2].mean()),
    }


def run(n):
    FOLDER.mkdir(exist_ok=True)
    with patch.object(bank, "FOLDER", FOLDER):
        order, rows = generate(n)
    scores = FOLDER / "tables.json"
    with patch.multiple(
        test, INDEX=INDEX, jobs=lambda: order, OUT=scores, SALTS=(0, 101370)
    ):
        test.prepare(n)
        result = test.battles(rows, [(j[2], len(j[-1])) for j in order])
    original = load()
    details = {
        "source": digest(Path(__file__)),
        "prefixes": digest(INDEX),
        "scores": digest(scores),
        "search": digest(Path("g101_intervention.py")),
        "early": describe([r for r in original if r["depth"] == 1]),
        "hard": describe(rows),
        "battle": result,
    }
    for k, kind in enumerate(("elite", "boss")):
        details[kind] = describe(
            [r for r in rows if (r["opening"] - BEGIN) // 10000 % 2 == k]
        )
    Path("results/graph101-hard.json").write_text(encode(details) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        run(int(sys.argv[1]))
