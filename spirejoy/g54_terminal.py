"""All-legal probes on the last battle. Do not condition inclusion on success."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import encode
from g53_play import settings
from g53_screen import execute
from g54_late import key, level_data
from g54_roll import BASE, lock, record
from g54_runner import BIN
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

FOLDER = BASE / "terminal"
REPS = 4


def src():
    return {
        "runner": lock(),
        "data": digest(BASE / "late2.json"),
        "code": digest(Path(__file__)),
    }


def tasks():
    data = level_data(2)
    out = []
    for i, (h, s, proof, plan, v, idx) in enumerate(data["states"]):
        for w in (0, 50):
            j = 12 * i + w // 50
            row = data["tries"][j]
            assert row[:3] == [h, s, plan + [[idx, 300, w]]]
            out.append((i, h, s, proof, idx, w, row[2], row[3]))
    return out


def call(t, dst, sweep=None):
    _i, h, s, proof, start, _w, plan, expected = t
    c, e = settings("team", h, s, False)
    c[0] = BIN
    e.update(
        SPIRE_TRAIL54="1",
        SPIRE_SCHEDULE54=encode(plan),
        SPIRE_FROM54="3",
        SPIRE_FORK53="1,2",
        SPIRE_REPS53=str(REPS),
    )
    if sweep is not None:
        c[5:] = ["sweep", dst, str(sweep), *c[7:]]
    g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    if record(g) != expected or key(g, start) != proof:
        raise ValueError("changed suffix")
    return g, arms


def target(t):
    i, h, s, _proof, start, w, _plan, _expected = t
    g, _ = call(t, None)
    choices = [
        j
        for j, (kind, _, n) in enumerate(g["trace54"])
        if j >= start and n > 1 and kind in (1, 2)
    ]
    if not choices:
        return []
    output = []
    with TemporaryDirectory(dir=BASE) as tmp:
        p = Path(tmp) / "data"
        for j in sorted({choices[0], choices[len(choices) // 2]}):
            r, arms = call(t, p, j)
            kind, opt, n = g["trace54"][j]
            if (
                [a["fork"] for a in arms]
                != [[j, 3, rep, u, n] for rep in range(REPS) for u in range(n)]
                or any(arms[opt][k] != r[k] for k in ("bosses", "won", "deck", "floor"))
                or any("cap" in a or a["retry"] or a["practice"] for a in arms)
            ):
                raise ValueError("invalid menu")
            row = next(x for x in decode(p) if x["index"] == j)
            if row["a"] != opt or row["n_classes"] != n or row["dtype"] != kind:
                raise ValueError("changed row")
            v = [evaluate(a, full=True) for a in arms]
            q = np.array([[x["won"], x["joy"]] for x in v]).reshape(REPS, n, 2)
            dst = FOLDER / f"{i}-{w}-{j}.npz"
            np.savez_compressed(dst, **row, pay=q, opening=s, hero=h, root=i, weight=w)
            output.append(
                [
                    dst.name,
                    digest(dst),
                    n,
                    int(q[:, :, 0].sum()),
                    int(np.ptp(q[:, :, 0].mean(0)) > 0),
                ]
            )
    return output


def samples():
    meta = json.loads((FOLDER / "manifest.json").read_text())
    if meta["source"] != src():
        raise ValueError("changed terminal collection")
    for f, d, *_ in meta["rows"]:
        p = FOLDER / f
        if digest(p) != d:
            raise ValueError("changed example")
        with np.load(p) as z:
            yield {k: x.item() if x.ndim == 0 else x for k, x in z.items()}


def main(n):
    FOLDER.mkdir(exist_ok=True)
    start = src()
    data = []
    counts = Counter()
    with ProcessPoolExecutor(n) as pool:
        for i, v in enumerate(pool.map(target, tasks()), 1):
            data.extend(v)
            for f, d, m, u, b in v:
                counts.update(menus=1, options=m, wins=u, spread=b)
            if i % 8 == 0:
                print(i, counts, flush=True)
    print(counts)
    (FOLDER / "manifest.json").write_text(
        encode({"source": start, "rows": data, "counts": counts})
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
