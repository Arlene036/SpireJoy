"""Audit simulated suffix policy draws independently before producing ranking targets."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from g6_run import graph
from g7_fit import features
from g8_data import mix
from g9_data import await_path
from g15_data import LABELS, payment
from g15_model import signal
from g16_collect import (
    ARMS,
    DATA,
    OUT,
    ROLES,
    STREAMS,
    TRAIN,
    digest,
    protocol,
    read,
    select,
    split,
    write,
)
from joy17_rewards import check
from joyrm.joy17 import Joy17RewardModel
from prism_cache import draw, stream


def policy(raw, x, valid, rho, strength):
    """Independent check in probability space after T and epsilon."""
    p = np.exp(mix(raw, 0.0).astype(float))
    mask = np.asarray(valid, bool)
    a = signal(np.asarray(x, dtype=float))[mask]
    if rho and len(a) > 1 and a.sum() > 0:
        q = np.exp(strength * (a - a.max()))
        p[mask] = (1 - rho) * p[mask] + rho * p[mask].sum() * q / q.sum()
    return 0.84 * p + 0.16 / len(p)


def streams(role, s, indices):
    source = stream(s ^ (0x9ABA60F if role == "Silent" else 0x1EDC344) ^ 0x41ED7AC5)
    return {(i, r): next(source) for i in sorted(indices) for r in range(1, 4)}


def audit(b, seed, mode, stats):
    rng = stream(seed)
    ticks = [next(rng) for _ in range(b["end"] - b["start"])]
    for (act, _, opts, a, j), (i, deck, _, raw, x, z) in zip(
        b["picks"], b["kg"], strict=True
    ):
        valid = [kind == 17 and str(n) in graph()["targets"] for kind, n in opts]
        p = policy(raw, x, valid, *ARMS[mode][:2])
        t = ticks[j - b["start"]]
        before = draw(mix(raw), t)
        f = np.asarray(valid)
        if (
            i != j
            or draw(mix(z), t) != a
            or not np.allclose(p, np.exp(mix(z)), atol=3e-6, rtol=0)
            or not np.allclose(features(deck, opts, act), x, atol=1e-6, rtol=0)
            or not np.array_equal(np.array(z)[~f], np.array(raw)[~f])
        ):
            raise ValueError(("policy replay failure", mode, b["fork"], i))
        stats.update(
            menus=1,
            active=int(raw != z),
            switched=int(a != before),
            mapped_before=int(f[before]),
            mapped_after=int(f[a]),
            skip_before=int(opts[before][0] == 18),
            skip_after=int(opts[a][0] == 18),
            skip_prob_err_sum=float(np.abs(p - np.exp(mix(raw)))[~f].sum()),
            tv_sum=float(0.5 * np.abs(np.exp(mix(z)) - np.exp(mix(raw))).sum()),
            support_before=float(signal(np.array(x[before]))),
            support_after=float(signal(np.array(x[a]))),
        )


def setup(mode):
    if json.loads((OUT / "sampling.json").read_text()) != protocol():
        raise ValueError("changed protocol")
    return {
        "mode": mode,
        "plan": digest(OUT / "sampling.json"),
        "reward": check(),
        "source": digest(Path(__file__)),
        "parent_labels": digest(LABELS / "records.json"),
    }


def score(mode):
    dest = OUT / mode / "labels"
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "spec.json", setup(mode))
    hashes = {}
    judge = Joy17RewardModel()
    for s in TRAIN:
        for role in ROLES:
            key = f"{role}-{s}"
            f = dest.parent / (key + ".gz")
            target = dest / (key + ".json")
            await_path(f, True)
            if not target.exists():
                g = read(DATA / f.name)[0]
                indices = select(g, role, s)
                prng = streams(role, s, indices)
                counts = Counter()
                values = {}
                for i, rows in split(g, read(f), indices).items():
                    for b in rows:
                        audit(b, prng[i, b["fork"][2]], mode, counts)
                    values[i] = (
                        np.array([payment(b, judge) for b in rows])
                        .reshape(len(STREAMS), -1, 3)
                        .tolist()
                    )
                write(target, {"g": digest(f), "roots": values, "stats": counts})
            if json.loads(target.read_text())["g"] != digest(f):
                raise ValueError("changed branch")
            hashes[key] = digest(target)
        print(mode, s, len(hashes), flush=True)
    write(dest / "records.json", hashes)


def records(mode):
    src = OUT / mode / "labels"
    if setup(mode) != json.loads((src / "spec.json").read_text()):
        raise ValueError("labels stale")
    hashes = json.loads((src / "records.json").read_text())
    for s in TRAIN:
        for h, role in enumerate(ROLES):
            key = f"{role}-{s}"
            f = src / (key + ".json")
            table = json.loads(f.read_text())
            old = json.loads((LABELS / f.name).read_text())
            if (
                digest(f) != hashes[key]
                or table["g"] != digest(src.parent / (key + ".gz"))
                or table["roots"].keys() != old["roots"].keys()
            ):
                raise ValueError("incomplete or modified comparisons")
            yield (
                (h, s),
                table["stats"],
                {
                    int(i): (np.asarray(old["roots"][i]), np.asarray(row))
                    for i, row in table["roots"].items()
                },
            )


def training(natural, mode):
    """Replace *only* policy streams 2,3. Always keep the number of streams fixed."""
    pairs = {}
    for key, _, roots in records(mode):
        for i, (a, b) in roots.items():
            if a[2:].shape != b.shape or not np.allclose(a.mean(0), natural[2][key, i]):
                raise ValueError("unmatched old branch")
            pairs[key, i] = np.concatenate([a[:2], b]).mean(0)
    if pairs.keys() != natural[2].keys():
        raise ValueError("unequal fork coverage")
    return (*natural[:2], pairs, natural[-1])


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        score(mode)
