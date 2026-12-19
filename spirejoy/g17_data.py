"""Audit stream identity and sample every arm's suffix without a forced PPO action."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g7_fit import features
from g8_data import mix
from g11_eval import wait_for
from g15_data import payment
from g15_model import signal
from g16_overlap import PACKAGE
from g17_collect import (
    DATA,
    OUT,
    REPS,
    ROLES,
    TRAIN,
    WEIGHT,
    choose,
    digest,
    protocol,
    read,
    verify,
    write,
)
from joyrm.joy17 import Joy17RewardModel
from prism_cache import draw, stream
from v9_data import decode

LABELS = OUT / "labels"


def draft_probs(raw, x, valid):
    """Independent check in probability space after conditional rescaling."""
    base = np.exp(mix(raw, 0).astype(float))
    mask = np.asarray(valid, bool)
    power = signal(np.asarray(x))[mask]
    if len(power) > 1 and np.any(power):
        v = base[mask] * np.exp(WEIGHT * power / 1.5)
        base[mask] = base[mask].sum() * v / v.sum()
    return 0.84 * base + 0.16 / len(base)


def split_rows(lines, rows):
    it = iter(rows)
    row = next(it, None)
    for b in lines:
        selected = []
        while row is not None and row["index"] < b["end"]:
            if (
                row["index"] < b["start"]
                or (selected and row["index"] <= selected[-1]["index"])
                or not row["sample"]
            ):
                raise ValueError("misplaced or duplicated suffix action")
            selected.append(row)
            row = next(it, None)
        for tower, n in enumerate(b["counts"]):
            if sum(int(r["is_combat"]) == tower for r in selected) != min(n, 4):
                raise ValueError("suffix reservoir size")
        if b["fork"][2] in REPS:
            yield b, selected
    if row is not None:
        raise ValueError("trailing learner rows")


def validate(b, rows, start):
    random = stream(start)
    ticks = [next(random) for _ in range(b["end"] - b["start"])]
    menus = {}
    for (act, _, offers, c, i), (j, deck, _, raw, x, z) in zip(
        b["picks"], b["kg"], strict=True
    ):
        valid = [kind == 17 and str(n) in graph()["targets"] for kind, n in offers]
        if (
            not (b["start"] <= i < b["end"])
            or i != j
            or i in menus
            or draw(mix(z), ticks[i - b["start"]]) != c
        ):
            raise ValueError("suffix draft sample drift")
        np.testing.assert_allclose(features(deck, offers, act), x, atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            np.exp(mix(z)), draft_probs(raw, x, valid), atol=2e-6, rtol=0
        )
        menus[i] = (deck, offers, act), mix(z), c
    for r in rows:
        idx = r["index"]
        if draw(r["logits"], ticks[idx - b["start"]]) != r["a"]:
            raise ValueError("wrong suffix action")
        if r["dtype"] == 10:
            (_, opts, _), logp, c = menus[idx]
            np.testing.assert_allclose(r["logits"], logp, rtol=0, atol=1e-5)
            if c != r["a"] or list(r["cls_kind"]) != [t[0] for t in opts]:
                raise ValueError("suffix labels shifted")
    return len(menus)


def route(row):
    return 2 if row["is_combat"] else int(row["dtype"] != 10)


def label(h, s, judge):
    f = DATA / f"{h}-{s}.gz"
    wait_for(f)
    g, *lines = read(f)
    indices = choose(g, h, s)
    verify(g, lines, indices)
    rng = stream(s ^ (0x9ABA60F if h == "Silent" else 0x1EDC344) ^ 0x41ED7AC5)
    streams = {(i, r): next(rng) for i in indices for r in REPS}
    outcomes = defaultdict(list)
    count = Counter(roots=len(indices), factual=len(indices))
    for b, rows in split_rows(lines, decode(f.with_suffix(".bin"))):
        i, _, r, _a, _n = b["fork"]
        count["draft_checks"] += validate(b, rows, streams[i, r])
        outcomes[i].append(payment(b, judge))
        count.update(
            branches=1,
            checked=len(rows),
            wins=int(b["won"]),
            caps=int(bool(b.get("cap"))),
        )
        for row in rows:
            if row["n_classes"] > 1:
                count[("draft", "other", "combat")[route(row)]] += 1
    roots = {}
    for i, v in outcomes.items():
        data = np.array(v).reshape(len(REPS), -1, 3)
        roots[i] = data.tolist()
        count.update(
            legal=data.shape[1],
            win_difference=int(np.count_nonzero(np.diff(data[:, :, 0], axis=0))),
            reward_difference=int(np.count_nonzero(np.diff(data[:, :, 2], axis=0))),
        )
    return {
        "inputs": [digest(f), digest(f.with_suffix(".bin"))],
        "natural": payment(g, judge),
        "roots": roots,
        "counts": count,
    }


def main():
    judge = Joy17RewardModel()
    LABELS.mkdir(exist_ok=True)
    manifest = {}
    totals = {h: Counter() for h in ROLES}
    for s in TRAIN:
        for h in ROLES:
            key = f"{h}-{s}"
            dest = LABELS / f"{key}.json"
            value = label(h, s, judge)
            totals[h].update(value["counts"])
            write(dest, value)
            manifest[key] = digest(dest)
        print(s, totals[ROLES[0]]["branches"], totals[ROLES[1]]["branches"], flush=True)
    wait_for(OUT / "inputs.json")
    if json.loads((OUT / "plan.json").read_text()) != protocol():
        raise ValueError("changed protocol")
    logs = json.loads((OUT / "inputs.json").read_text())
    if set(logs) != set(manifest) or any(
        json.loads((LABELS / f"{k}.json").read_text())["inputs"] != row
        for k, row in logs.items()
    ):
        raise ValueError("trajectory digest mismatch")
    write(OUT / "receipts.json", manifest)
    write(
        Path("results/graph17-training.json"),
        {
            "plan": protocol(),
            "records": digest(OUT / "receipts.json"),
            "inputs": digest(OUT / "inputs.json"),
            "totals": totals,
            "labels": digest(Path(__file__)),
            "reward": digest(PACKAGE),
        },
    )


if __name__ == "__main__":
    main()
