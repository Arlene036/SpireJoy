"""Audit a separate frozen actor's short forks. Never supplies training targets."""

import json
from collections import Counter, defaultdict
from hashlib import sha256

from cascade_reward import transfers
from effect_rules import load_vocab
from loom_trial import ROOT
from stride_collect import ROOT as BANK
from stride_collect import actors
from stride_coverage import names
from stride_data import FIT
from stride_expand import BINARY
from v5_report import CARDS
from v9_collect import ROLES, digest, read
from v9_score import raw

STARTS = 24


def observe(b, name):
    events = b["events"]
    graph = raw(b, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    _, refreshed = transfers(events, graph)
    marks = set()
    plays = set()
    for i, (_, _, _, e) in events:
        if e[0] in ("draw", "play") and e[2].removesuffix("_CARD") == name:
            marks.add(e[0])
            if e[0] == "play":
                plays.add(i)
                if len(plays) > 1:
                    marks.add("twice")
        if not plays:
            continue
        if refreshed.get(i) == "auto":
            marks.add("then_auto")
        if e[0] == "draw" and not e[3]:
            marks.add("then_draw")
        if e[0] == "gain" and e[1] > 0:
            marks.add("then_gain")
        if e[0] == "discard":
            marks.add("then_discard")
    if {"then_draw", "then_gain", "then_auto"} <= marks:
        marks.add("all_three")
    return marks


def report(starts=STARTS):
    if not 0 < starts <= len(FIT):
        raise ValueError("outside fit split")
    v = load_vocab()
    result = {}
    hashes = list(map(digest, [BINARY, *actors()]))
    fingerprint = sha256()
    for hero in ROLES:
        totals = Counter()
        counts = {k: Counter() for k in CARDS[hero]}
        for j, s in enumerate(FIT[:starts]):
            folder = BANK / "full" / str(j)
            if json.loads((folder / "config.json").read_text()) != [
                "train",
                *hashes,
                [s],
            ]:
                raise ValueError("wrong collector")
            summary = json.loads((folder / "summary.json").read_text())[hero]
            p = folder / f"{hero}-{s}.gz"
            fingerprint.update(bytes.fromhex(digest(p)))
            parent, *children = read(p)
            grid = defaultdict(dict)
            for g in children:
                i, _, rep, a, n = g["fork"]
                if (
                    "won" in g
                    or not 0 <= a < n
                    or not 0 <= rep < 2
                    or (a, rep) in grid[i]
                ):
                    raise ValueError("invalid short branch")
                grid[i][a, rep] = g["suffix"]
            if (
                summary["menus"] != len(grid)
                or summary["forks"] != len(children)
                or len(grid) != len(parent["picks"])
            ):
                raise ValueError("missing screens")
            for _, _, opts, choice, i in parent["picks"]:
                if len(grid[i]) != len(opts) * 2:
                    raise ValueError("incomplete menu")
                h = min(map(len, grid[i].values()))
                totals.update(
                    menus=1, options=len(opts), branches=len(grid[i]), empty=int(h == 0)
                )
                if not h:
                    continue
                if h > 3:
                    raise ValueError("unexpected long branch")
                for a, key in names(v, opts).items():
                    if key not in counts:
                        continue
                    c = counts[key]
                    c.update(options=1, sampled=int(a == choice))
                    for rep in range(2):
                        c.update(paths=1)
                        c.update(
                            set().union(*(observe(b, key) for b in grid[i][a, rep][:h]))
                        )
        result[hero] = {"counts": counts, "totals": totals}
    return {
        "starts_per_hero": starts,
        "inputs": fingerprint.hexdigest(),
        "actor": hashes,
        "roles": result,
    }


if __name__ == "__main__":
    (ROOT / "exposure.json").write_text(json.dumps(report(), indent=2) + "\n")
