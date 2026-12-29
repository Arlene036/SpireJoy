"""Conditional performance at unseen boss resets. No gradient or selection on these fights."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g62_schedule import stamp as plan_stamp
from g65_panel import paired
from g76_schedule import HOLD, HOLD_COUNT
from g79_schedule import curriculum
from g80_play import BASE, KEYS, TEST, settings, stamp
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

ACTORS = (*KEYS, "base", "prior", "bridge", "restore", "rerank", "sharpen", "cold")
PAIRS = (
    ("full", "strict"),
    ("cold", "sharpen"),
    ("sharpen", "strict"),
    ("cold", "full"),
    ("full", "win"),
    ("full", "base"),
    ("full", "prior"),
    ("full", "bridge"),
    ("strict", "prior"),
    ("rerank", "prior"),
    ("strict", "rerank"),
    ("restore", "prior"),
    ("strict", "restore"),
    ("full", "bare"),
)


def validate(exam, train):
    starts = {row[1] for row in exam}
    target = {(h, k): HOLD_COUNT for h in HEROES for k in ("entry", "fight")}
    if (
        len(starts) != len(exam)
        or starts.intersection(train)
        or starts.intersection(TEST)
        or Counter((row[0], row[2]) for row in exam) != target
    ):
        raise ValueError("overlapping or missing test starts")


def play(job):
    key, (h, s, k, cut, _) = job
    cmd, env = settings(key, h, s, False)
    env.update(SPIRE_PREFIX62=encode(cut), SPIRE_TRAIL54="1")
    g = json.loads(execute(cmd, env).stdout)
    n = len(cut)
    if (
        g["retry"]
        or g["practice"]
        or g["restart62"] != n
        or g["trace54"][:n] != cut
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError(("prefix mismatch", h, s))
    f = offset(g, n, True)
    b = g["bosses"][str(f)]
    act = 1 if k == "entry" else 2
    d, i, m = g["trace54"][n]
    if b["room"] != "boss" or b["act"] != act or d not in (1, 2) or m < 2:
        raise ValueError(("wrong start", h, s, d, m))
    axes = credit(b, limit=window(b, True))[0]
    return dict(
        hero=h,
        opening=s,
        act=act,
        boss=b["boss"],
        menu=[d, m],
        initial=b["original"],
        first=i,
        clear=int(b["cleared"]),
        turns=b["turns"],
        j=scalar(axes),
        **axes,
    )


def collect(key, workers, exam):
    header = {
        "policy": stamp(key),
        "exam": digest(HOLD),
        "code": digest(Path(__file__)),
    }
    file = BASE / (key + ".exam")
    if not file.exists():
        with file.open("x") as out:
            print(encode(header), file=out)
    with file.open() as f:
        if json.loads(next(f)) != header:
            raise ValueError("stale evaluation")
        rows = list(map(json.loads, f))
    if len(rows) < len(exam):
        with ThreadPoolExecutor(workers) as pool, file.open("a") as out:
            for v in pool.map(play, ((key, x) for x in exam[len(rows) :])):
                print(encode(v), file=out, flush=True)
                rows.append(v)
    if [(v["hero"], v["opening"]) for v in rows] != [(h, s) for h, s, *_ in exam]:
        raise ValueError("missing result")
    print(key, len(rows), sum(r["clear"] for r in rows), flush=True)
    return rows


def summarize(rows):
    if any(
        len(
            {
                encode(
                    [
                        r[k]
                        for k in ("hero", "opening", "act", "boss", "initial", "menu")
                    ]
                )
                for r in xs
            }
        )
        > 1
        for xs in zip(*rows.values(), strict=True)
    ):
        raise ValueError("changed starting fight")
    out = {"n": len(rows["full"]), "scores": {}, "differences": {}}
    for key, v in rows.items():
        z = {
            k: float(np.mean([r[k] for r in v]))
            for k in ("clear", "turns", "burst", "chain", "flow", "reuse", "j")
        }
        z["wins"] = sum(r["clear"] for r in v)
        out["scores"][key] = z
    for a, b in PAIRS:
        d = {
            k: np.array([r[k] - s[k] for r, s in zip(rows[a], rows[b], strict=True)])
            for k in ("first", "clear", "j")
        }
        out["differences"][a + "-" + b] = {
            "first_changes": int(np.count_nonzero(d["first"])),
            "gains": int((d["clear"] > 0).sum()),
            "losses": int((d["clear"] < 0).sum()),
            "clear": paired(d["clear"]),
            "j": paired(d["j"]),
        }
    return out


def main(workers, keys):
    exam = json.loads(HOLD.read_text())
    validate(exam, {s for batch in curriculum("full") for _, s, *_ in batch})
    data = {key: collect(key, workers, exam) for key in keys or ACTORS}
    if keys:
        return
    report = {
        "code": digest(Path(__file__)),
        "exam": digest(HOLD),
        "plan": plan_stamp(curriculum("full")),
        "policies": {k: stamp(k) for k in data},
        "logs": {k: digest(BASE / (k + ".exam")) for k in data},
        "combined": summarize(data),
        "heroes": {
            h: {
                str(t): summarize(
                    {
                        k: [r for r in rows if r["hero"] == h and r["act"] == t]
                        for k, rows in data.items()
                    }
                )
                for t in (1, 2)
            }
            for h in HEROES
        },
    }
    Path("results/graph80-exam.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
