"""One fixed terminal endpoint, plus a separate check of repeated early activity."""

import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

from accord_flow import diagnostic
from duet_report import later
from duet_reward import Duet, evidence
from effect_rules import load_vocab
from horizon_audit import audit
from horizon_choices import files
from horizon_collect import ROOT
from horizon_fit import ARMS, validated
from horizon_reward import bonus, engine, repeated, split
from horizon_transfer import audit as transfer
from horizon_trial import BASES, DEV, validate
from match_report import cluster
from pulse_report import play_checks
from pulse_reward import Pulse
from v5_report import CARDS
from v9_collect import ROLES, digest
from vector_report import games


def measure(role, runs, *, extended):
    rule = Duet(role)
    vocab = load_vocab()
    offers, takes, checks, timing = Counter(), Counter(), Counter(), Counter()
    menus, skips = Counter(), Counter()
    rows = []
    for g in runs:
        for act, _, opts, a, _ in g["picks"]:
            cards = {
                i: vocab[k][1].removesuffix("_CARD")
                for i, (kind, k) in enumerate(opts)
                if kind == 17
            }
            if not cards:
                continue
            menus[act] += 1
            offers.update(set(cards.values()))
            if a in cards:
                takes[cards[a]] += 1
            if opts[a][0] == 18:
                skips[act] += 1
        s = rule.base.target(g)
        q = rule.target(g)
        win = int(g["won"])
        row = {
            "win": win,
            "high": int(s >= rule.base.reference["cut"]),
            "pulse": s,
            "finale": q,
            "size": len(g["deck"]),
        }
        rows.append(row)
        if extended != ("suffix" in g):
            raise ValueError("different observation mode")
        if win:
            checks.update(play_checks(g, role))
            for boss in g["bosses"].values():
                timing.update(later(boss))
            _, facts = evidence(g)
            checks["complement"] += int(facts["linked"] > 0)
            checks["repeat_complement"] += int(facts["turns"] >= 2)
            if extended:
                earlier, _ = split(g)
                xs = [engine(b) for b in earlier]
                row.update(recurrence=repeated(xs), horizon=bonus(True, q, xs))
        elif extended:
            row.update(recurrence=0.0, horizon=0.0)
    wins = [r for r in rows if r["win"]]
    if not wins:
        raise ValueError("no victory to describe")
    keys = ["size", "pulse", "finale"] + (["recurrence", "horizon"] if extended else [])
    return rows, {
        "starts": len(rows),
        "wins": len(wins),
        "high": sum(r["high"] for r in wins),
        "under30": sum(r["size"] < 30 for r in wins),
        "means_won": {k: fmean(r[k] for r in wins) for k in keys},
        "per_start": {k: fmean(r[k] for r in rows) for k in keys if k != "size"},
        "menus": menus.total(),
        "skips": skips.total(),
        "act": [[skips[i], menus[i]] for i in (1, 2, 3)],
        "picks": {k: [takes[k], offers[k]] for k in CARDS[role]},
        "usage": timing,
        "events": checks,
        "joint": diagnostic(runs, rows),
    }


def paired_mean(a, b, field):
    by_index = np.array(
        [[y[field] - x[field] for x, y in zip(a[k], b[k], strict=True)] for k in ROLES]
    ).mean(0)
    n = len(by_index)
    ix = np.random.default_rng(96544).integers(n, size=(5000, n))
    return {
        "mean": float(by_index.mean()),
        "interval": np.quantile(by_index[ix].mean(1), [0.025, 0.975]).tolist(),
    }


def paired(a, b):
    result = cluster(a, b)
    result["recurrence_per_start"] = paired_mean(a, b, "recurrence")
    return result


def public_training(training):
    """Omit the optimizer RNG field from the aggregate. Keep local manifests intact."""
    return {
        tag: dict(d, config={k: v for k, v in d["config"].items() if k != "seed"})
        for tag, d in training.items()
    }


def report():
    training = {k: validated(k) for k in ARMS}
    if any(m["training"] != training["binary"]["training"] for m in training.values()):
        raise ValueError("training arms used different samples")
    fixed = json.loads((ROOT / "choices.json").read_text())
    if fixed["weights"] != {k: digest(p) for k, p in files().items()}:
        raise ValueError("different fixed-menu policies")
    out = {
        "dev": [DEV.start, DEV.stop - 1],
        "training": public_training(training),
        "fixed": fixed,
        "stability": audit(),
        "transfer": transfer(),
        "actors": {},
        "roles": {},
        "paired": {},
    }
    ref = json.loads(Path("results/pivot.json").read_text())
    if out["dev"] != ref["panel"]:
        raise ValueError("changed development openings")
    all_rows = {}
    for label in (*BASES, *ARMS):
        folder, policies = validate(label)
        out["actors"][label] = list(map(digest, policies))
        all_rows[label] = {}
        for k in ROLES:
            record = out["roles"].setdefault(
                k,
                {
                    "community": ref["roles"][k]["community"],
                    "cut": Pulse(k).reference["cut"],
                    "policies": {},
                },
            )
            rows, meta = measure(k, list(games(folder, k, DEV)), extended=label in ARMS)
            if label in BASES:
                old = ref["roles"][k]["policies"][label]
                if (
                    old["wins"],
                    old["proxy_high"],
                    old["observed_only"],
                    ref["actors"][label],
                ) != (meta["wins"], meta["high"], meta["picks"], out["actors"][label]):
                    raise ValueError("legacy reference drift")
            record["policies"][label] = meta
            all_rows[label][k] = rows
    for a, b in (
        ("binary", "horizon"),
        ("finale", "horizon"),
        ("binary", "finale"),
        ("instinct", "horizon"),
        ("duet", "horizon"),
        ("pivot", "horizon"),
    ):
        out["paired"][b + "_vs_" + a] = (paired if a in ARMS else cluster)(
            all_rows[a], all_rows[b]
        )
    return out


if __name__ == "__main__":
    (ROOT / "report.json").write_text(
        json.dumps(report(), indent=2, allow_nan=False) + "\n"
    )
