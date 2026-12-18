"""Offline fork review. No server, persistence, feedback collection or training hook."""

import argparse
import json
from pathlib import Path

import numpy as np

from horizon_collect import BINARY
from pulse_reward import Pulse, measure, norm_styles, raw_styles
from switch_review import display_menu
from v2_blind import deck, entity
from v9_collect import ROLES, collect, digest, read
from v9_data import decode
from weave_capture import ROOT
from weave_forks import SAMPLE, folder, identity, verify
from weave_trial import weights

TAGS = ("weave", "binary")


def screens(tag):
    return ROOT / ("screen-" + tag)


def record():
    for k in reversed(TAGS):
        b, c, d = weights(k)
        collect(screens(k), [b, c], SAMPLE, "panel", 1, actor=BINARY, draft=d)


def outcome(g, rule):
    follow = []
    for _, floor, options, j, _ in g["picks"]:
        kind, key = options[j]
        follow.append(
            [
                floor,
                entity(key) if kind == 17 else "跳过" if kind == 18 else f"选项 {kind}",
            ]
        )
    x = measure(g)
    styles = norm_styles(raw_styles(x), rule.reference["knots"]) if x else None
    score = rule.score(x) if x else None
    return {
        "won": g["won"],
        "styles": styles,
        "score": score,
        "cut": rule.reference["cut"],
        "high": score is not None and score >= rule.reference["cut"],
        "floor": g["floor"],
        "deck": deck(g["deck"]),
        "follow": follow,
    }


def entry(tag, role, seed):
    from v8_model import N

    log = screens(tag) / f"{role}-{seed}.gz"
    (trace,) = read(log)
    games = read(folder(tag) / log.name)
    p = verify(games)
    g, *children = games
    if (
        trace.keys() != g.keys()
        or any(g[k] != trace[k] for k in g if k not in ("picks", "end"))
        or [x[:4] for x in trace["picks"]] != [x[:4] for x in g["picks"]]
    ):
        raise ValueError("different trajectory")
    rows = list(decode(log.with_suffix(".bin")))
    if len(rows) != len(g["picks"]) or len(rows) != trace["end"]:
        raise ValueError("lost decision")
    if p is None:
        return None
    i = g["picks"].index(p)
    r = rows[i]
    ids = r["cat"][:, N.C.XC["X_ID_MAIN"]]
    if (
        r["a"] != p[3]
        or r["index"] != i
        or r["dtype"] != 10
        or not np.array_equal(r["cls_kind"], [o[0] for o in p[2]])
        or any(k == 17 and ids[r["cls_tok"][j]] != x for j, (k, x) in enumerate(p[2]))
    ):
        raise ValueError("menu mismatch")
    cards, relics, opts = display_menu(r, N.C)
    rule = Pulse(role)
    return {
        "policy": tag,
        "role": role,
        "slot": SAMPLE.index(seed) + 1,
        "floor": p[1],
        "size": sum(cards.values()),
        "deck": list(cards.items()),
        "relics": relics,
        "options": opts,
        "chosen": p[3],
        "results": [outcome(b, rule) for b in children],
    }


def render():
    cases = []
    for tag in TAGS:
        params = weights(tag)
        if json.loads((screens(tag) / "config.json").read_text()) != [
            "panel",
            *map(digest, [BINARY, *params]),
            list(SAMPLE),
        ] or json.loads((folder(tag) / "config.json").read_text()) != identity(params):
            raise ValueError("different replay policy")
        for role in reversed(ROLES):
            for s in SAMPLE:
                item = entry(tag, role, s)
                if item is not None:
                    cases.append(item)
    template = Path("weave_review.html").read_text()
    if template.count("__CASES__") != 1:
        raise ValueError("template changed")
    data = json.dumps(
        cases, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    (ROOT / "forks.html").write_text(template.replace("__CASES__", data))
    print(len(cases), "menus", sum(len(m["options"]) for m in cases), "options")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=("record", "render"))
    {"record": record, "render": render}[cli.parse_args().command]()
