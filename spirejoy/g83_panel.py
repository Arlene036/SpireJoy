"""One train-independent eligible menu per new seed, then every legal option.

Vary the graph only at the fork. Continue all options with the final full policy.
Drop the stream used to select the menu. Never select a card by ID.
"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g27_graph import COEFS
from g53_screen import execute
from g55_bank import FIELDS, offset, pay
from g65_panel import paired
from g70_panel import analyze as analyze_policy
from g70_signal import compare
from g71_signal import eligible, matched_returns, summary
from g83_play import BASE, settings, stamp
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

START = 207700000
COUNT = 128
REPS = 2
ROOT = BASE / "panel"


def analyze(row):
    return analyze_policy(row)


def collect(job):
    h, s, source = job
    out = ROOT / f"{h}-{s}.json"
    if out.exists():
        row = json.loads(out.read_text())
        if row["source"] != source or row["hero"] != h or row["opening"] != s:
            raise ValueError("stale menu")
        return row
    c, e = settings("full", h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if g["retry"] or g["practice"] or g["restart62"]:
        raise ValueError("bad root")
    row = {"hero": h, "opening": s, "source": source, "status": "missing"}
    menus = []
    context = {x[0]: x for x in g["kg"]}
    for menu in g["picks"]:
        act, floor, cards, idx, j = menu
        if (
            len(cards) < 3
            or len(cards) > 6
            or sum(k == 18 for k, _ in cards) != 1
            or not all(k in (17, 18) for k, _ in cards)
        ):
            continue
        bias = np.asarray(context[j][4]) @ COEFS["strong"]
        if np.ptp([b for b, (k, _) in zip(bias, cards, strict=True) if k == 17]) > 1e-6:
            menus.append(menu)
    if menus:
        act, floor, cards, idx, j = menus[(s - START) % len(menus)]
        n = len(cards)
        _, _, _, raw, edges, z = context[j]
        bias = np.asarray(edges) @ COEFS["strong"]
        with TemporaryDirectory() as tmp:
            c[5:7] = ["sweep", Path(tmp) / "fork", str(j)]
            e.update(SPIRE_FORK53="10", SPIRE_REPS53=str(REPS + 1))
            ref, *arms = map(json.loads, execute(c, e).stdout.splitlines())
            snap = next(x for x in decode(Path(tmp) / "fork") if x["index"] == j)
            if snap["dtype"] != 10 or snap["n_classes"] != n or snap["a"] != idx:
                raise ValueError("wrong snapshot")
            snap["edge"] = edges
        if (
            ref["trace54"] != g["trace54"]
            or any(
                ref[k] != g[k] or arms[idx][k] != g[k]
                for k in ("won", "deck", "floor", "bosses")
            )
            or [x["fork"] for x in arms]
            != [[j, act, u, i, n] for u in range(REPS + 1) for i in range(n)]
            or any(x["retry"] or x["practice"] for x in arms)
        ):
            raise ValueError("failed factual replay")
        f = offset(g, j, False)
        if any(
            x["bosses"][str(i)] != g["bosses"][str(i)] for i in range(f) for x in arms
        ):
            raise ValueError("different history")
        if any("cap" in x for x in arms):
            row["status"] = "cap"
        else:
            row.update(
                status="ok",
                act=act,
                floor=floor,
                take=[k == 17 for k, _ in cards],
                raw=raw,
                bias=bias.tolist(),
                scores=z,
                boss_target=np.array(
                    [
                        int(act < 3 and evaluate(x, full=True)["acts"] >= act)
                        for x in arms[n:]
                    ]
                )
                .reshape(REPS, n)
                .tolist(),
                observed=[min(3, len(x["bosses"]) - f) for x in arms[n:]],
                returns=np.array([pay(x, f) for x in arms[n:]])
                .reshape(REPS, n, len(FIELDS))
                .tolist(),
            )
            analyze(row)
            np.savez_compressed(out.with_suffix(".npz"), **snap)
            row["snapshot"] = digest(out.with_suffix(".npz"))
    out.with_suffix(".tmp").write_text(encode(row))
    out.with_suffix(".tmp").replace(out)
    return row


def run(n):
    ROOT.mkdir(exist_ok=True)
    meta = {"actor": stamp("full"), "code": digest(Path(__file__)), "reps": REPS}
    with ProcessPoolExecutor(n) as pool:
        data = list(
            pool.map(
                collect,
                [(h, s, meta) for s in range(START, START + COUNT) for h in HEROES],
            )
        )
    out = {"source": meta, "heroes": {}}
    for h in HEROES:
        rows = [x for x in data if x["hero"] == h and x["status"] == "ok"]
        scores = [analyze(r) for r in rows]
        out["heroes"][h] = {
            "n": len(rows),
            "total": COUNT,
            "options": sum(len(r["take"]) for r in rows),
            "caps": sum(r["status"] == "cap" and r["hero"] == h for r in data),
            "deltas": {
                k: {j: paired([t[k][j] for t in scores]) for j in v}
                for k, v in scores[0].items()
            },
        }
    Path("results/graph83-panel.json").write_text(encode(out) + "\n")


def cross_score(values, targets):
    """Select by one trajectory per action and grade on the paired held stream."""
    v = np.asarray(values, dtype=float)
    out = compare(v)
    c = np.asarray(targets, dtype=float)
    if c.shape != v.shape[:2] or not np.isin(c, (0, 1)).all():
        raise ValueError("unaligned boss indicators")
    j = v[:, :, FIELDS.index("joy")]
    w = v[:, :, FIELDS.index("win")]
    metrics = {"B": c, "strict": (j + w) / 2, "full": (j + w + 0.10 * c) / 2}
    reports = {**dict(zip(FIELDS, v.transpose(2, 0, 1), strict=True)), **metrics}
    contrasts = {}
    for name, score in metrics.items():
        top = np.isclose(score, score.max(1, keepdims=True), atol=1e-12, rtol=0)
        d = top / top.sum(1, keepdims=True) - 1 / top.shape[1]
        contrasts[name] = d
        out[name] = {
            "fit": float((d * score).sum(1).mean()),
            **{k: float((d * m[::-1]).sum(1).mean()) for k, m in reports.items()},
        }
    diff = contrasts["full"] - contrasts["strict"]
    out["added"] = {
        "change": float(np.any(diff != 0, axis=1).mean()),
        **{k: float((diff * m[::-1]).sum(1).mean()) for k, m in reports.items()},
    }
    return out


def transfer():
    ready = stamp("full")
    ref = Path("results/graph83-panel.json")
    panel = json.loads(ref.read_text())
    out = {"code": digest(Path(__file__)), "panel": digest(ref), "by_hero": {}}
    for h in HEROES:
        data = []
        complete = []
        per_fight = []
        count = Counter()
        for s in range(START, START + COUNT):
            row = json.loads((ROOT / f"{h}-{s}.json").read_text())
            if (row["hero"], row["opening"], row["source"]["actor"]) != (h, s, ready):
                raise ValueError("inconsistent menu")
            if row["status"] == "ok":
                x = cross_score(matched_returns(row), row["boss_target"])
                per_fight.append(compare(row["returns"]))
                data.append(x)
                count.update(row["observed"])
                if eligible(row):
                    complete.append(x)
        if len(data) != panel["heroes"][h]["n"]:
            raise ValueError("panel drift")
        out["by_hero"][h] = {
            **summary(data),
            "complete": summary(complete),
            "per_observed_fight": summary(per_fight),
            "observed": count,
        }
    Path("results/graph83-signal.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
    transfer()
