"""Held-out, evaluation-only interventions at the first playable multi-option hand."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import g123_bank as bank
from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g55_bank import offset
from g65_panel import paired
from g124_play import BASE, file, read, settings, stamp
from v8_collect import digest
from v9_data import decode

REPS = 8
ACTOR = "joint"
ROOT = BASE / "hands"
OUT = Path("results/graph124-hands.json")
CARDS = ("MASTER_PLANNER", "CORROSIVE_WAVE", "GRAND_FINALE")
FIELDS = ("clear", "three", "stage", "now", "local", "J", "won")


def options(row, words, t):
    return np.asarray(
        [
            i
            for i, (kind, pos) in enumerate(
                zip(row["cls_kind"], row["cls_tok"], strict=True)
            )
            if kind in (1, 2) and name(words[row["cat"][pos, 17]][1]) == t
        ],
        dtype=int,
    )


def collect(game):
    seed = game["opening"]
    c, e = settings(ACTOR, "Silent", seed, False)
    e["SPIRE_TRAIL54"] = "1"
    words = vocab()
    first = {}
    for _, _, opts, i, j in game["picks"]:
        a, x = opts[i]
        if a == 17:
            t = name(words[x][1])
            if t in CARDS:
                first.setdefault(t, j)
    if first.keys() != game["usage"].keys() & set(CARDS):
        raise ValueError("draft mismatch")
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "cal"
        cmd = c.copy()
        cmd[5:7] = ["trace-cal", p]
        g = json.loads(execute(cmd, e).stdout)
        ac, ae = settings(ACTOR, "Silent", seed, True)
        ae["SPIRE_TRAIL54"] = "1"
        reference = execute(ac, ae)
        rows = [
            row
            for row in map(json.loads, reference.stderr.splitlines())
            if isinstance(row, list) and len(row) == 4
        ]
        if (
            sha256(encode(rows).encode()).hexdigest() != game["trace54"]
            or json.loads(reference.stdout)["trace54"] != g["trace54"]
            or any(g[k] != game[k] for k in ("floor", "won", "picks"))
        ):
            raise ValueError("changed prefix")
        seen = {}
        for row in decode(p):
            if row["dtype"] != 1 or row["n_classes"] < 2:
                continue
            j = row["index"]
            for t, after in first.items():
                if j > after and t not in seen and len(options(row, words, t)):
                    seen[t] = j
    results = {}
    for t, j in seen.items():
        dst = ROOT / f"{seed}-{j}.npz"
        with patch.object(bank, "REPS", REPS):
            if (
                not dst.exists()
                and bank.sweep(c, e, g, 1, j, offset(g, j, True), dst) == "cap"
            ):
                raise ValueError("incomplete fork")
        results[t] = [str(dst), digest(dst)]
    return results


def measure(row, which):
    out = row["results"]
    z = row["logits"]
    if out.shape != (REPS, len(z), len(bank.FIELDS)) or not np.all(
        out[:, :, bank.FIELDS.index("matched")] == 1
    ):
        raise ValueError("unmatched encounter")
    other = np.setdiff1d(np.arange(len(z)), which)
    if not len(which) or not len(other):
        raise ValueError("no comparison action")
    a = which[z[which].argmax()]
    b = other[z[other].argmax()]
    return (
        len(z),
        int(z.argmax() == a),
        np.stack(
            [
                out[:, i, :][:, [bank.FIELDS.index(k) for k in FIELDS]].mean(0)
                for i in (a, b)
            ]
        ),
    )


def report():
    expected = json.loads(Path("results/graph124-opportunity.json").read_text())[ACTOR]
    if expected["source"] != digest(file(ACTOR)):
        raise ValueError("changed sample")
    words = vocab()
    m = json.loads((ROOT / "manifest.json").read_text())
    if m["source"] != source():
        raise ValueError("changed dependency")
    result = {"source": source(), "paired_streams": REPS, "groups": {}}
    for t in CARDS:
        pairs = []
        total = top = 0
        for d in m["items"]:
            if t not in d:
                continue
            path, h = d[t]
            if digest(Path(path)) != h:
                raise ValueError("changed fork")
            with np.load(path) as r:
                n, k, pair = measure(r, options(r, words, t))
                total += n
                top += k
                pairs.append(pair)
        if len(pairs) != expected["data"][t]["legal"]:
            raise ValueError("coverage mismatch")
        row = {"openings": len(pairs), "top": top, "actions": total}
        for i, k in enumerate(FIELDS):
            a, b = np.asarray(pairs)[:, :, i].T
            row[k] = {
                "play": float(a.mean()),
                "other": float(b.mean()),
                "difference": paired(a - b),
                "higher": int(sum(a > b)),
                "lower": int(sum(a < b)),
            }
        result["groups"][t] = row
    return result


def source():
    return {
        "actor": stamp(ACTOR),
        "panel": digest(file(ACTOR)),
        "dependencies": {
            str(p): digest(p)
            for p in map(
                Path,
                (
                    "audit124_hand.py",
                    "g123_bank.py",
                    "g118_bank.py",
                    "g119_bank.py",
                    "g120_bank.py",
                    "g65_panel.py",
                    "results/graph124-opportunity.json",
                ),
            )
        },
    }


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    lock = ROOT / "lock.json"
    origin = source()
    if lock.exists() and origin != json.loads(lock.read_text()):
        raise ValueError("stale forks")
    lock.write_text(encode(origin))
    games = [r for r in read(ACTOR)["Silent"] if r["usage"].keys() & set(CARDS)]
    items = []
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for d in pool.map(collect, games):
            items.append(d)
            print(len(items), len(games), flush=True)
    if origin != source():
        raise ValueError("changed dependencies")
    (ROOT / "manifest.json").write_text(encode({"source": origin, "items": items}))
    OUT.write_text(encode(report()) + "\n")
