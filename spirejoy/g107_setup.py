"""Retrospective execution test. Never imported by policy, search, or training."""

import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g55_bank import offset as battle_id
from g56_policy import offset
from g91_receipts import prob
from g100_bank import FIELDS, labels
from g106_eval import file, read
from g106_play import settings, stamp
from g107_dev import variant
from g107_legal import OBSERVER
from g107_runner import BIN
from joyrm.settled30 import credit, scalar, trace, window
from v8_collect import digest
from v9_data import decode

KEY = "MASTER_PLANNER"
REPS = 8
MODES = (35, 47, 48)


def target(row, idx):
    ids = row["cat"][row["cls_tok"], 17]
    return np.isin(ids, idx) & np.isin(row["cls_kind"], (1, 2))


def roots(r, idx, p):
    c, e = settings("full", r["hero"], r["opening"], False)
    e["SPIRE_TRAIL54"] = "1"
    c[5:7] = ["trace-cal", p]
    g = json.loads(execute(c, e).stdout)
    c[0] = BIN
    if g != json.loads(execute(c, e).stdout) or any(
        g[t] != r[t] for t in ("won", "floor", "picks")
    ):
        raise ValueError("legacy replay changed")
    took = min(
        j
        for _, _, offer, a, j in g["picks"]
        if offer[a][0] == 17 and offer[a][1] in idx
    )
    tables = {x[0]: x[5] for x in g["probes51"]}
    stats = []
    first = None
    for row in decode(p):
        j = row["index"]
        if j <= took or row["dtype"] != 1 or row["n_classes"] < 2:
            continue
        hit = target(row, idx)
        if not hit.any():
            continue
        raw = row["logits"] - offset(tables[j])
        stats.append(
            [
                int(hit[row["a"]]),
                float(prob(raw)[hit].sum()),
                float(prob(row["logits"])[hit].sum()),
            ]
        )
        if first is None:
            first = (g["trace54"][:j], raw, hit)
    if first is None:
        raise ValueError("no legal play")
    return first, stats


EXTRA = (
    "played_same_battle",
    "new_sly",
    "new_draw",
    "new_discard",
    "new_auto",
    "after_draw_discard_auto",
    "marked_link",
    "productive_link",
    "score_increment",
    "choice_after_redraw",
    "outlet_after_redraw",
    "opportunity_after_redraw",
    "other_outlet_after_redraw",
)


GRAPH = Path("knowledge/graph.json")


@cache
def suppliers():
    roles = json.loads(GRAPH.read_text())["roles"]["discard"]
    return {
        i
        for i, (kind, t) in vocab().items()
        if kind == "card" and name(t).removesuffix("_CARD") in roles
    }


def availability(log, drawn):
    prompt = legal = distinct = False
    for pos, hand, targets, plays in log:
        if any(uid not in hand for _, uid in plays):
            raise ValueError("missing card instance")
        ready = {u for u in hand if drawn.get(u, pos) < pos}
        if not ready:
            continue
        prompt |= bool(ready.intersection(targets))
        for cid, uid in plays:
            if cid not in suppliers():
                continue
            legal = True
            if uid is not None and ready - {uid}:
                distinct = True
    return [int(prompt), int(legal), int(legal or prompt), int(distinct)]


def funnel(b):
    """Compare raw UID evidence with the more restrictive RM eligibility rules."""
    events = b["events"]
    seen = b["observed"]
    if len(events) != len(seen):
        raise ValueError("missing status snapshots")
    starts = {i for i, (_, _, _, e) in events if e[0] == "play" and name(e[2]) == KEY}
    if not starts:
        return [0] * len(EXTRA)
    first = min(starts)
    prior = set(seen[first][1])
    new, draw, dropped, auto = set(), set(), set(), set()
    after = set()
    drawn = {}
    for i, (_, _, _, e) in events:
        if i <= first:
            continue
        new.update(set(seen[i][1]) - prior)
        if e[0] not in ("draw", "discard", "play") or e[1] not in new:
            continue
        uid = e[1]
        if e[0] == "draw":
            draw.add(uid)
            drawn.setdefault(uid, i)
        if e[0] == "discard":
            dropped.add(uid)
            if uid in draw:
                after.add(uid)
        if e[0] == "play" and e[3] and uid in dropped:
            auto.add(uid)
    limit = window(b, True)
    ticks, links = trace(b, limit=limit)
    other = [t for t in links if t[0] not in starts or t[2] != "marked"]
    z, counts = credit(b, limit=limit)
    with patch("joyrm.settled30.trace", return_value=(ticks, other)):
        base, without = credit(b, limit=limit)
    return [
        1,
        *(int(bool(s)) for s in (new, draw, dropped, auto, after & auto)),
        int(len(links) > len(other)),
        int(counts["marked"] > without["marked"]),
        scalar(z) - scalar(base),
        *availability(b.get("legal107", []), drawn),
    ]


def outcome(a, f):
    return [*labels(a, f), *funnel(a["bosses"][str(f)])]


def test(r, idx, p):
    (cut, raw, hit), stats = roots(r, idx, p)
    j = len(cut)
    n = len(hit)
    modes = {}
    for mode in MODES:
        c, e = settings("full", r["hero"], r["opening"], False)
        variant(c, e, mode, 65)
        e.update(SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(cut), SPIRE_CHECK51="1")
        if mode == 35:
            c[0] = OBSERVER
            e.update(SPIRE_FORK53="1,2", SPIRE_REPS53=str(REPS))
            c[5:7] = ["sweep", p, str(j)]
        else:
            c[5:7] = ["trace-cal", p]
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        row = next(decode(p))
        f = battle_id(g, j, True)
        probe = g["probes51"][0]
        z = row["logits"]
        if (
            g["restart62"] != j
            or g["trace54"][:j] != cut
            or probe[0] != j
            or row["index"] != j
            or not np.array_equal(target(row, idx), hit)
            or not np.allclose(z - offset(probe[5]), raw, atol=1e-4)
        ):
            raise ValueError("wrong state")
        if mode == 35:
            act = g["bosses"][str(f)]["act"]
            if [a["fork"] for a in arms] != [
                [j, act, b, i, n] for b in range(REPS) for i in range(n)
            ] or any(
                arms[row["a"]][k] != g[k] for k in ("won", "bosses", "floor", "deck")
            ):
                raise ValueError("incomplete forks")
            if not any(a["bosses"][str(f)].get("legal107") for a in arms):
                raise ValueError("no legality log")
            y = np.array([outcome(a, f) for a in arms]).reshape(REPS, n, -1)
            if not y[:, :, 6].all():
                raise ValueError("censored")
        modes[str(mode)] = [float(prob(z)[hit].sum()), int(hit[z.argmax()])]
    return {
        "observed": np.sum(stats, axis=0).tolist(),
        "menus": len(stats),
        "options": n,
        "target_options": int(hit.sum()),
        "net": float(prob(raw)[hit].sum()),
        "modes": modes,
        "now": y[:, hit].mean((0, 1)).tolist(),
        "others": y[:, ~hit].mean((0, 1)).tolist(),
    }


def main():
    ids = [i for i, (kind, t) in vocab().items() if kind == "card" and name(t) == KEY]
    rows = [r for r in read("full")["Silent"] if KEY in r["usage"]]
    with TemporaryDirectory() as d:
        samples = [test(r, ids, Path(d) / "rows") for r in rows]
    if len(samples) != 5 or sum(x["menus"] for x in samples) != 60:
        raise ValueError("changed cohort")
    out = {
        "prior": stamp("full"),
        "source": digest(Path(__file__)),
        "tools": digest(BIN),
        "observer": digest(OBSERVER),
        "roles": digest(GRAPH),
        "instrumentation": digest(Path("g107_legal.py")),
        "runs": digest(file("full")),
        "streams": REPS,
        "fields": [*FIELDS, *EXTRA],
        "samples": samples,
    }
    Path("results/graph107-setup.json").write_text(encode(out) + "\n")
    print(
        "first legal decision", np.mean([list(x["modes"].values()) for x in samples], 0)
    )
    for k in ("now", "others"):
        print(k, np.mean([x[k] for x in samples], 0))


if __name__ == "__main__":
    main()
