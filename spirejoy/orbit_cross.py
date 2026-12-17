"""Cross policy views at inference. Both full models were jointly trained."""

import argparse
import json

import numpy as np

from accord_flow import support
from orbit_trial import DEV, ROOT, actors, validate_split
from pulse_reward import REFERENCE, Pulse
from soft_fit import check
from v9_collect import ACTOR, ROLES, collect, digest, read

OUTCOMES = ("wins", "high", "joint")

CROSS = {
    "orbit_win": ("orbit_win", "orbit_win"),
    "rules_build": ("orbit", "orbit_win"),
    "rules_combat": ("orbit_win", "orbit"),
    "orbit": ("orbit", "orbit"),
}


def views(pair, files):
    build, combat = pair
    return [files[build][0], files[combat][1], files[build][2]]


def run(jobs):
    validate_split()
    files = {label: actors(label) for label in ("orbit", "orbit_win")}
    for label, pair in CROSS.items():
        lineup = views(pair, files)
        path = ROOT / ("eval-" + label)
        if pair[0] != pair[1]:
            collect(path, lineup[:2], DEV, "eval", jobs, draft=lineup[2])
        check(path, lineup, DEV, "eval")


def outcomes(game, rule):
    if "fork" in game or type(game["won"]) is not bool:
        raise ValueError("expected autonomous game")
    if not game["won"]:
        return (0, 0, 0)
    score = rule.target(game)
    paid = any(support(b)["joint_hits"] for b in game["bosses"].values())
    return 1, int(score >= rule.reference["cut"]), int(paid)


def compare(cells):
    """Average over the two swap orders, keeping all outcomes paired by start."""
    if set(cells) != set(CROSS):
        raise ValueError("incomplete crossing")
    x = np.stack([cells[label] for label in CROSS], axis=0).astype(float)
    if x.ndim != 3 or x.shape[2] != 3 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("expected arm by opening by outcome")
    if np.any((x < 0) | (x > 1)) or np.any(x[:, :, 0:1] < x[:, :, 1:]):
        raise ValueError("invalid outcomes")
    base, b, c, joint = x
    contrasts = {
        "total": joint - base,
        "build": ((b - base) + (joint - c)) / 2,
        "combat": ((c - base) + (joint - b)) / 2,
        "interaction": joint - b - c + base,
    }
    idx = np.random.default_rng(96893).integers(x.shape[1], size=(5000, x.shape[1]))
    result = {}
    for label, rows in contrasts.items():
        limits = np.quantile(rows[idx].mean(1), [0.025, 0.975], axis=0)
        result[label] = {
            t: {"mean": float(rows[:, i].mean()), "interval": limits[:, i].tolist()}
            for i, t in enumerate(OUTCOMES)
        }
    return result


def summarize():
    source = ROOT / "report.json"
    report = json.loads(source.read_text())
    if report["collector"] != digest(ACTOR) or report["calibration"] != digest(
        REFERENCE
    ):
        raise ValueError("changed collector or scorer")
    files = {label: actors(label) for label in ("orbit", "orbit_win")}
    data = {k: {} for k in ROLES}
    audit = {"collector": digest(ACTOR), "main": digest(source), "arms": {}}
    for label, pair in CROSS.items():
        path = ROOT / ("eval-" + label)
        hashes = check(path, views(pair, files), DEV, "eval")[1:]
        arm = {"actors": hashes, "roles": {}}
        for k in ROLES:
            rule = Pulse(k)
            rows = []
            for s in DEV:
                (game,) = read(path / f"{k}-{s}.gz")
                rows.append(outcomes(game, rule))
            data[k][label] = np.asarray(rows)
            total = data[k][label].sum(0).tolist()
            arm["roles"][k] = dict(zip(OUTCOMES, total, strict=True), starts=len(rows))
            if pair[0] == pair[1]:
                ref = report["roles"][k]["policies"][label]
                if hashes != report["actors"][label] or total != [
                    ref["wins"],
                    ref["proxy_high"],
                    ref["support"]["joint"],
                ]:
                    raise ValueError("main outcomes did not replicate")
        audit["arms"][label] = arm
    data["pooled"] = {
        label: np.mean([data[k][label] for k in ROLES], axis=0) for label in CROSS
    }
    audit["contrasts"] = {k: compare(arr) for k, arr in data.items()}
    (ROOT / "cross.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=6)
    run(cli.parse_args().jobs)
    summarize()
