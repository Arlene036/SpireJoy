"""Matched all-action simulator outcomes, separate from the archived search scores."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g56_policy import offset
from g111_rescue import settings, stamp
from g112_bank import file, load, start_key
from g112_entries import tune
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g113")
TEST = [b + i for b in (274100000, 274300000, 274500000, 274700000) for i in range(250)]
REPS = 2


def select(rows, g, first):
    probes = {j: (idx, dt, act, z) for j, idx, _, dt, act, z, *_ in g["probes51"]}
    choices = {}
    for r in rows:
        if not r["is_combat"] or r["n_classes"] < 2:
            continue
        j = r["index"]
        idx, t, act, z = probes.pop(j)
        if t != r["dtype"] or idx < first:
            raise ValueError("inconsistent menu")
        if act != 2 or idx - first >= 3 or t not in (1, 2):
            continue
        search = offset(z)
        if np.ptp(search) == 0:
            continue
        score = r["logits"] * np.float32(0.30)
        raw = score - search
        gap = float(score.max() - score[raw.argmax()])
        priority = (gap, float(np.ptp(search)), -j)
        if idx not in choices or priority > choices[idx][0]:
            choices[idx] = (priority, dict(r, logits=score, search=search, a=0))
    if probes:
        raise ValueError("missing decisions")
    return choices


def branch(h, s, cut, idx, r, tmp):
    c, e = settings("blend", h, s, False)
    tune(e, "net")
    j, n = len(cut), r["n_classes"]
    e.update(
        SPIRE_PREFIX62=encode(cut),
        SPIRE_TRAIL54="1",
        SPIRE_STREAM="113043131",
        SPIRE_FORK53=str(r["dtype"]),
        SPIRE_REPS53=str(REPS),
    )
    c[5:7] = ["sweep", tmp, str(j)]
    g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    m = next(decode(tmp))
    if (
        m["index"] != j
        or g["trace54"][:j] != cut
        or g["restart62"] != j
        or any(
            not np.array_equal(m[key], r[key])
            for key in ("cat", "cont", "cls_kind", "cls_tok")
        )
        or [a["fork"] for a in arms]
        != [[j, 2, u, i, n] for u in range(REPS) for i in range(n)]
        or g["bosses"] != arms[m["a"]]["bosses"]
    ):
        raise ValueError("changed hand or unpaired branches")
    labels = []
    for a in arms:
        b = a["bosses"][str(idx)]
        if a["practice"] or a["retry"] or "cap" in a or b["act"] != 2:
            raise ValueError("invalid branch")
        labels.append([int(b["cleared"]), scalar(credit(b, limit=window(b, True))[0])])
    return np.array(labels).reshape(REPS, n, 2)


def one(job):
    split, r = job
    h, s, first = r["hero"], r["opening"], r["first"]
    c, e = settings("blend", h, s, False)
    tune(e, "saving")
    e.update(
        SPIRE_STREAM="112010000" if split == "train" else "112020000",
        SPIRE_PREFIX62=encode(r["cut"]),
        SPIRE_TRAIL54="1",
    )
    with TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.bin"
        c[5:7] = ["trace-cal", trace]
        g = json.loads(execute(c, e).stdout)
        n = len(r["cut"])
        if (
            g["trace54"][:n] != r["cut"]
            or g["restart62"] != n
            or g["practice"]
            or g["retry"]
            or start_key(g["bosses"][str(first)]) != r["key"]
        ):
            raise ValueError("invalid entry")
        out = []
        for idx, (_, m) in select(decode(trace), g, first).items():
            y = branch(h, s, g["trace54"][: m["index"]], idx, m, Path(tmp) / "fork.bin")
            p = BASE / split / f"{s}-{idx - first}.npz"
            np.savez_compressed(p, **m, outcome=y)
            out.append([idx - first, digest(p)])
        return [h, s, out]


def path(split):
    return BASE / f"{split}.json"


def key(split):
    return {
        "actor": stamp("blend"),
        "version": digest(Path(__file__)),
        "entries": digest(file(split)),
        "split": split,
    }


def data(split, workers=None):
    rows = load(split)
    jobs = [(split, r) for h in HEROES for r in rows[h]]
    p = path(split)
    if workers and not p.exists():
        (BASE / split).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(workers) as pool:
            records = list(pool.map(one, jobs))
        p.write_text(encode([key(split), records]))
    meta, records = json.loads(p.read_text())
    if meta != key(split):
        raise ValueError("changed source")
    for (_, r), (h, s, items) in zip(jobs, records, strict=True):
        if (
            (h, s) != (r["hero"], r["opening"])
            or s in TEST
            or len({z[0] for z in items}) != len(items)
        ):
            raise ValueError("invalid split")
        for idx, sha in items:
            f = BASE / split / f"{s}-{idx}.npz"
            if digest(f) != sha or idx not in range(3):
                raise ValueError("changed fork")
            with np.load(f, allow_pickle=False) as arr:
                m = {k: (x.item() if x.ndim == 0 else x) for k, x in arr.items()}
            y = m.pop("outcome")
            if y.shape != (REPS, m["n_classes"], 2) or not ((0 <= y) & (y <= 1)).all():
                raise ValueError("invalid outcomes")
            yield h, s, m, y


def pairs(y):
    scores = y[:, :, 0] * (0.7 + 0.3 * y[:, :, 1])
    return np.where(((scores[:, :, None] - scores[:, None, :]) > 0.02).all(0))


if __name__ == "__main__":
    for split in sys.argv[2:]:
        samples = list(data(split, int(sys.argv[1])))
        for hero in HEROES:
            v = [y for h, _, _, y in samples if h == hero]
            print(
                split,
                hero,
                len(v),
                sum(len(x[0]) * REPS for x in v),
                sum(bool(len(pairs(x)[0])) for x in v),
                flush=True,
            )
