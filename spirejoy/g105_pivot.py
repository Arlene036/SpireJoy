"""Find decisions near the last boss where play can still change the whole-run result."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import encode
from g53_screen import execute
from g104_play import settings, stamp
from g105_bank import BASE
from g105_frontier import group, path
from v8_collect import digest

PIVOTS = BASE / "pivots.json"


def candidates():
    for row in group("new") + group("legacy"):
        b = row["best"]
        bosses = [
            ix for ix, act, _, _, room in b["gates"] if act == 3 and room == "boss"
        ]
        if len(bosses) < 2:
            continue
        a = b["actions"]
        ix = [i for i in range(bosses[-1], len(a)) if a[i][0] in (1, 2) and a[i][2] > 1]
        for gap in (1, 3, 6, 12, 20):
            if gap <= len(ix):
                yield row["hero"], row["opening"], a[: ix[-gap]], gap


def sweep(task):
    i, (h, s, cut, gap) = task
    c, e = settings("practice", h, s, False)
    j = len(cut)
    e.update(
        SPIRE_TRAIL54="1",
        SPIRE_STREAM=str(105750000 + i),
        SPIRE_FORK53="1,2",
        SPIRE_REPS53="2",
        SPIRE_PREFIX62=encode(cut),
    )
    with TemporaryDirectory(dir=BASE) as tmp:
        c[5:7] = ["sweep", Path(tmp) / "decision.bin", str(j)]
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    n = g["trace54"][j][2]
    if (
        g["trace54"][:j] != cut
        or g["restart62"] != j
        or n < 2
        or [a["fork"] for a in arms]
        != [[j, 3, r, k, n] for r in range(2) for k in range(n)]
        or any(a["retry"] or a["practice"] for a in arms)
    ):
        raise ValueError("invalid intervention")
    y = [int(a["won"]) for a in arms]
    return [
        h,
        s,
        j,
        gap,
        n,
        sum(y),
        sum(len(set(v)) > 1 for v in (y[:n], y[n:])),
        sum("cap" in a for a in arms),
    ]


def read(n=0):
    spec = {
        "source": digest(Path(__file__)),
        "banks": [digest(path(k)) for k in ("new", "legacy")],
        "actor": stamp("practice"),
    }
    inputs = list(candidates())
    if n and not PIVOTS.exists():
        with ThreadPoolExecutor(n) as pool:
            rows = list(pool.map(sweep, enumerate(inputs)))
        PIVOTS.write_text(encode({"spec": spec, "rows": rows}))
    data = json.loads(PIVOTS.read_text())
    if spec != data["spec"]:
        raise ValueError("pivot mismatch")
    for (h, s, a, g), v in zip(inputs, data["rows"], strict=True):
        if [h, s, len(a), g] != v[:4]:
            raise ValueError("stale menu")
    return data["rows"]


if __name__ == "__main__":
    for v in read(int(sys.argv[1])):
        print(v, flush=True)
