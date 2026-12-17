"""Detailed replay audit for wins with large losses after the last play.

This is a selected diagnostic cohort. The replay has no role in training,
thresholds, model selection or inference. Only aggregated results are public.
"""

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from pulse_reward import Pulse
from pulse_trace import observations, without_extra
from span_data import ROOT
from span_latency import aggregate, summary
from span_trial import DEV, POLICIES, verify
from v9_collect import ACTOR, ROLES, digest, read


def recurrent(packets, shift=0):
    """Same target and status instance, different turns AND changed amounts."""
    hits = defaultdict(list)
    for i, (t, loss, _, choices) in enumerate(packets):
        amount = packets[(i + shift) % len(packets)][2]
        matches = [c for c in choices if c[3] == amount]
        if len(matches) == 1 and matches[0][-1]:
            hits[matches[0][:3]].append((t, amount, loss))
    return sum(
        sum(row[2] for row in group)
        for group in hits.values()
        if any(t != u and n != m for t, n, _ in group for u, m, _ in group)
    )


def tail(boss, strict=False):
    last = {t: i for i, (t, _, _, e) in boss["events"] if t and e[0] == "finish"}
    idx = []
    all_rows = observations(boss, indices=idx, require_player=strict)
    return [
        row
        for i, row in zip(idx, all_rows, strict=True)
        if row[0] in last and i > last[row[0]]
    ]


def count(boss):
    packets = tail(boss)
    length = len(packets)
    observed = recurrent(packets)
    explicit = recurrent(tail(boss, True))
    rotated = sum(recurrent(packets, q) for q in range(1, length)) / max(1, length - 1)
    eligible = sum(row[1] for row in packets)
    if not 0 <= explicit <= observed <= eligible or not 0 <= rotated <= eligible:
        raise ValueError("invalid delayed match")
    return Counter(
        eligible=eligible, recurrent=observed, explicit=explicit, rotated=rotated
    )


def replay(item):
    role, seed, files, game, checks = item
    extra = ["--draft", files[2]] if len(files) == 3 else []
    trace = json.loads(
        subprocess.check_output(
            [ACTOR, *files[:2], role, str(seed), "trace-eval", "-", *extra]
        )
    )
    if without_extra(trace) != {k: v for k, v in game.items() if k != "suffix"}:
        raise ValueError("additional observation changed replay")
    rule = Pulse(role)
    high = rule.target(game) >= rule.reference["cut"]
    out = Counter(runs=1, high=int(high))
    for boss in trace["bosses"].values():
        out.update(count(boss))
    out.update(
        tail=sum(c["tail"] for c in checks),
        matched=int(out["recurrent"] > 0),
        matched_high=int(high and out["recurrent"] > 0),
    )
    if out["tail"] < out["eligible"]:
        raise ValueError("inconsistent coverage")
    return out


def audit(label, jobs):
    folder, files = verify(label)
    result = {
        "actors": list(map(digest, files)),
        "simulator": digest(ACTOR),
        "roles": {},
    }
    for role in ROLES:
        tasks = []
        totals = Counter()
        for seed in DEV:
            (game,) = read(folder / f"{role}-{seed}.gz")
            if not game["won"]:
                continue
            totals["wins"] += 1
            checks = summary(game)
            if aggregate(checks)["large_tail"]:
                tasks.append((role, seed, files, game, checks))
        with ThreadPoolExecutor(jobs) as executor:
            for row in executor.map(replay, tasks):
                totals.update(row)
        result["roles"][role] = totals
        print(label, role, totals, flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=POLICIES)
    cli.add_argument("--jobs", type=int, default=3)
    a = cli.parse_args()
    result = audit(a.label, a.jobs)
    (ROOT / ("trace-" + a.label + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
