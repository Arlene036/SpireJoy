"""Separate combat sampling and potion planning in a post-hoc crossed evaluation."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g91_eval as runner
from g26_eval import HEROES, encode
from g65_panel import paired
from g101_screen import switch
from g104_eval import file
from g104_eval import read as original
from g104_play import ARMS, BASE, TEST
from g104_play import settings as initial
from g104_play import stamp as origin
from v8_collect import digest

EXTRA = {"cold": ARMS["full"], "potions": ARMS["full"]}
KEYS = ("full", "cold", "potions", "saving")
FIELDS = ("act1", "act2", "won", "complete_j", "cap", "joy_win")


def settings(k, h, s, audit=True):
    if k not in EXTRA:
        raise ValueError(k)
    c, e = initial("full", h, s, audit)
    if k == "cold":
        e["SPIRE_FAMILIES60"] = "0.30,1,1"
    else:
        switch(e, 35, 1001)
    return c, e


def stamp(k):
    _, e = settings(k, "Silent", 0)
    return origin("full") | {
        "key": k,
        "source_eval": digest(Path(__file__)),
        "sampler": {n: v for n, v in e.items() if n.startswith("SPIRE_")},
    }


def binding():
    return patch.multiple(
        runner, BASE=BASE, ARMS=EXTRA, TEST=TEST, settings=settings, stamp=stamp
    )


def read(k):
    if k not in EXTRA:
        return original(k)
    with binding():
        return runner.read(k)


def checked():
    actors = {k: (stamp(k) if k in EXTRA else origin(k)) for k in KEYS}
    a, b, c, d = [actors[k]["sampler"] for k in KEYS]
    if (
        a | {"SPIRE_FAMILIES60": d["SPIRE_FAMILIES60"]} != b
        or a | {"SPIRE_BLIND51": d["SPIRE_BLIND51"]} != c
        or b | {"SPIRE_BLIND51": c["SPIRE_BLIND51"]} != d
        or a in (b, c)
    ):
        raise ValueError("non-factorial settings")
    return actors


def report():
    import torch

    import g103_audit as ref
    from g104_audit import actor

    torch.set_num_threads(1)
    results = {k: read(k) for k in KEYS}
    with patch.multiple(
        ref,
        actor=lambda _: actor("full"),
        settings=settings,
        stamp=stamp,
        COLD=("cold",),
        corrected=lambda _: True,
        SWAPS={},
    ):
        parity = {k: ref.validate(k) for k in EXTRA}
    out = {
        "actors": checked(),
        "files": {k: digest(file(k)) for k in KEYS},
        "parity": parity,
    }
    for h in HEROES:
        scores = {
            k: [
                r | {"joy_win": int(r["won"] and r["complete_j"] >= 0.7)} for r in by[h]
            ]
            for k, by in results.items()
        }
        totals = {
            k: {t: sum(x[t] for x in block) for t in FIELDS}
            for k, block in scores.items()
        }
        pairs = {}
        for a, b in (
            ("cold", "full"),
            ("potions", "full"),
            ("saving", "cold"),
            ("saving", "potions"),
        ):
            pairs[a + "-" + b] = {
                t: paired(
                    [x[t] - y[t] for x, y in zip(scores[a], scores[b], strict=True)]
                )
                for t in FIELDS
            }
        out[h] = {"counts": totals, "comparisons": pairs}
    Path("results/graph104-temperature.json").write_text(encode(out) + "\n")


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    checked()
    if sys.argv[1] == "report":
        report()
    else:
        with binding():
            runner.play(sys.argv[1], int(sys.argv[2]))
