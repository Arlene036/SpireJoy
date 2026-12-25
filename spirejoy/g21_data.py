"""Verify every suffix stream and score both arms with no action or graph information."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g7_fit import features
from g8_data import mix, views
from g11_eval import wait_for
from g15_data import payment
from g16_overlap import PACKAGE
from g17_data import REPS, split_rows
from g21_collect import ARMS, OUT, ROLES, choose, digest, read, spec, verify, write
from joyrm.joy17 import Joy17RewardModel
from prism_cache import draw, stream
from v9_data import decode


def mass(raw, x, z, opts):
    valid = np.array([kind == 17 and str(v) in graph()["targets"] for kind, v in opts])
    if not np.array_equal(np.array(raw)[~valid], np.array(z)[~valid]):
        raise ValueError("unmapped score drift")
    if not np.any(x) and raw != z:
        raise ValueError("unsupported correction")
    delta = np.exp(mix(z, 0).astype(float)) - np.exp(mix(raw, 0).astype(float))
    if abs(delta[valid].sum()) > 2e-6 or (np.abs(delta[~valid]) > 2e-6).any():
        raise ValueError("changed group probability")


def check_tail(game, rows, initial):
    random = stream(initial)
    ticks = [next(random) for _ in range(game["end"] - game["start"])]
    menus = {}
    for (act, _, opts, c, i), (j, deck, _, raw, x, z) in zip(
        game["picks"], game["kg"], strict=True
    ):
        if (
            i != j
            or i in menus
            or not game["start"] <= i < game["end"]
            or draw(mix(z), ticks[i - game["start"]]) != c
        ):
            raise ValueError("new stream or action")
        if not np.allclose(features(deck, opts, act), x, rtol=0, atol=1e-6):
            raise ValueError("feature mismatch")
        mass(raw, x, z, opts)
        menus[i] = opts, mix(z), c
    for row in rows:
        i = row["index"]
        if draw(row["logits"], ticks[i - game["start"]]) != row["a"]:
            raise ValueError("sample mismatch")
        if row["dtype"] == 10:
            opts, logp, c = menus[i]
            if (
                c != row["a"]
                or list(row["cls_kind"]) != [v[0] for v in opts]
                or not np.allclose(logp, row["logits"], rtol=0, atol=1e-5)
            ):
                raise ValueError("wrong suffix labels")
    return len(menus)


def label(k, h, s, judge):
    src = OUT / k / f"{h}-{s}.gz"
    wait_for(src)
    g, *lines = read(src)
    idx = choose(g, h, s)
    verify(g, lines, idx)
    counts = Counter(
        starts=1, natural_wins=int(g["won"]), roots=len(idx), replayed=len(idx)
    )
    views(g, h, s, src.with_suffix(".bin"), counts)
    for p, (_, _, _, raw, x, z) in zip(g["picks"], g["kg"], strict=True):
        mass(raw, x, z, p[2])
    if k in ("combat", "build", "joint"):
        ref = OUT / "base" / src.name
        a, *b = read(ref)
        if (
            a != g
            or digest(ref.with_suffix(".bin")) != digest(src.with_suffix(".bin"))
            or [t["fork"] for t in b] != [t["fork"] for t in lines]
        ):
            raise ValueError("not a matched fork")
    rng = stream(s ^ (0x9ABA60F if h == "Silent" else 0x1EDC344) ^ 0x41ED7AC5)
    streams = {(i, r): next(rng) for i in idx for r in REPS}
    vals = defaultdict(list)
    for game, rows in split_rows(lines, decode(src.with_suffix(".tail"))):
        i, _, r, _, _ = game["fork"]
        counts["suffix_drafts"] += check_tail(game, rows, streams[i, r])
        counts.update(
            branches=1,
            rows=len(rows),
            wins=int(game["won"]),
            caps=int(bool(game.get("cap"))),
        )
        vals[i].append(payment(game, judge))
    roots = {i: np.asarray(vals[i]).reshape(2, -1, 3).tolist() for i in idx}
    counts["legal"] = sum(len(v[0]) for v in roots.values())
    return {
        "counts": counts,
        "roots": roots,
        "natural": payment(g, judge),
        "files": [digest(src.with_suffix(ext)) for ext in (".gz", ".bin", ".tail")],
    }


def receipt(k):
    return Path(f"results/graph21-data-{k}.json")


def manifest(k):
    folder = OUT / k
    return {
        "files": {
            n: digest(folder / (n + ".json")) for n in ("inputs", "labels", "plan")
        },
        "validator": digest(Path(__file__)),
        "reward": digest(PACKAGE),
    }


def validate(k):
    if (
        json.loads((OUT / k / "plan.json").read_text()) != spec(k)
        or manifest(k) != json.loads(receipt(k).read_text())["inputs"]
    ):
        raise ValueError("changed source or observations")


def main(k):
    rm = Joy17RewardModel()
    labels = {}
    folder = OUT / k
    wait_for(folder / "plan.json")
    if json.loads((folder / "plan.json").read_text()) != spec(k):
        raise ValueError("different sampling design")
    stats = {h: Counter() for h in ROLES}
    for s in ARMS[k][2]:
        for h in ROLES:
            row = label(k, h, s, rm)
            labels[f"{h}-{s}"] = row
            stats[h].update(row["counts"])
        print(k, s, len(labels), flush=True)
    wait_for(folder / "inputs.json")
    if {j: v["files"] for j, v in labels.items()} != json.loads(
        (folder / "inputs.json").read_text()
    ):
        raise ValueError("rollout digest drift")
    write(folder / "labels.json", labels)
    write(receipt(k), {"totals": stats, "inputs": manifest(k)})
    print(k, stats, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name in ARMS:
            main(name)
