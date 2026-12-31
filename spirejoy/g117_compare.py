"""Paired repeated starts. Average fresh streams before resampling openings."""

import sys
from pathlib import Path
from statistics import fmean

from g26_eval import HEROES, encode
from g65_panel import paired
from g117_play import NEW, settings, stamp
from g117_replay import MODES, N, gather
from v8_collect import digest

LEARNED = (*NEW, *(k + "_net" for k in NEW))
PAIRS = (
    ("rescue", "imitate"),
    ("rescue_net", "imitate_net"),
    ("rescue_net", "net"),
    ("imitate_net", "net"),
    *(
        (k, "standard")
        for k in ("rescue", "imitate", "cold", "reserve", "saving", "net")
    ),
    ("saving", "cold"),
    ("saving", "reserve"),
)


def aggregate(trials):
    if len(trials) != N or any(x["cap"] for x in trials):
        raise ValueError("incomplete streams")
    return {
        **{
            k: fmean(t[k] for t in trials)
            for k in ("clear", "joy", "three", "act2", "won")
        },
        **{k: fmean(t["axes"][k] for t in trials) for k in trials[0]["axes"]},
        "any": int(any(x["clear"] for x in trials)),
        "varied": int(len({x["clear"] for x in trials}) > 1),
    }


def group(rows, pairs):
    if not rows or len({r["opening"] for r, _ in rows}) != len(rows):
        raise ValueError("require one battle per opening")
    values = {k: [aggregate(d[k]) for _, d in rows] for k in rows[0][1]}
    return {
        "n": len(rows),
        "arms": {
            k: {key: fmean(x[key] for x in v) for key in v[0]}
            for k, v in values.items()
        },
        "pairs": {
            a + "-" + b: {
                key: paired(
                    [x[key] - y[key] for x, y in zip(values[a], values[b], strict=True)]
                )
                for key in values[a][0]
            }
            for a, b in pairs
        },
    }


def split(rows, pairs):
    out = {}
    for h in HEROES:
        entries = [(r, d) for r, d in rows if r["hero"] == h]
        out[h] = {
            "unique": len(entries),
            "loss": group([(r, d) for r, d in entries if r["lost"]], pairs),
            "fourth": group([(r, d) for r, d in entries if r["number"] == 4], pairs),
        }
    return out


def report(n=0):
    new = gather(
        "hold",
        LEARNED,
        n,
        actor=settings,
        labels=[stamp(k) for k in LEARNED],
        name="newhold",
    )
    base = gather("hold", MODES, 0)
    train = gather("train", ("standard",), 0)
    if {r["opening"] for r, _ in train} & {r["opening"] for r, _ in base}:
        raise ValueError("shared checkpoint")
    rows = []
    for (s, a), (t, b) in zip(base, new, strict=True):
        if s != t:
            raise ValueError("state mismatch")
        rows.append((s, a | b))
    result = {
        "code": digest(Path(__file__)),
        "train": split(train, ()),
        "hold": split(rows, PAIRS),
        "streams": N,
    }
    return result


def main(n):
    result = report(n)
    for h, vals in result["hold"].items():
        for k in ("loss", "fourth"):
            print(
                h,
                k,
                {a: round(x["clear"], 4) for a, x in vals[k]["arms"].items()},
                vals[k]["pairs"]["rescue-imitate"]["clear"],
            )
    Path("results/graph117-encounters.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
