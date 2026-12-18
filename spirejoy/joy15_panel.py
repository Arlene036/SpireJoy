"""Preselect observable effects before any counterfactual is measured."""

import argparse
import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

from joy14_eval import PANELS, actors, folder
from joy15_probe import ROOT, RUNNER
from joyrm.realized import timeline
from v9_collect import ROLES, digest, read
from v9_score import raw

# Development offsets only, chosen for diagnostic mechanism coverage.
PANEL = {
    "Ironclad": [(7, "burn"), (10, "burn"), (8, "growth"), (12, "growth")],
    "Silent": [(2, "generator"), (3, "generator"), (76, "auto"), (122, "refund")],
}


def target(b, focus):
    """One permanent play and a second, distinct permanent play per battle.

    A fallback is a process control. It is not a witnessed interaction.
    """
    seq, plays = timeline(b)
    graph = raw(b, k=max(t for _, (t, *_) in seq), detail=True)
    lo, n = b["original"]
    orig = {i: p for i, p in plays.items() if not p.generated and lo <= p.uid < lo + n}
    power_after = set()
    for k, (_, _, _, a) in seq:
        if a[0] == "gen" and k > 0:
            prev = seq[k - 1][1][3]
            if prev[0] == "flash" and prev[2] == "self":
                power_after.add(prev[1])

    def matches(p):
        if focus == "auto":
            return p.auto and p.source is not None
        if focus == "refund":
            return p.auto and p.source is not None and p.seen("gain")
        if focus == "generator":
            return any(a[1] in power_after and a[3] for _, a in p.events["power"])
        if focus == "growth":
            return any(
                a[1] == "Strength" and a[2] > 0 and a[3] for _, a in p.events["power"]
            )
        if focus == "burn":
            return any(
                a[1] != p.uid and lo <= a[1] < lo + n for _, a in p.events["burn"]
            )
        raise ValueError(focus)

    upstream = [i for i, p in orig.items() if matches(p)]
    pairs = []
    for i, p in orig.items():
        for q in graph["parents"][i]:
            if q in orig and orig[q].turn == p.turn and orig[q].uid != p.uid:
                pairs.append((q, i))
    # Trace a direct transfer first. For persistent effects and compression,
    # the second target is a later beneficiary candidate, not proven causal.
    for x in upstream:
        for a, d in pairs:
            if x in (a, d):
                return [orig[x].uid, orig[d if a == x else a].uid], focus, "transfer"
        for i, p in orig.items():
            if i > x and p.uid != orig[x].uid and p.seen("hit"):
                return [orig[x].uid, p.uid], focus, "later"
    if pairs:
        a, d = min(
            pairs, key=lambda k: (orig[k[0]].seen("hit"), not orig[k[1]].seen("hit"), k)
        )
        return [orig[a].uid, orig[d].uid], "other", "transfer"
    distinct = list(dict.fromkeys(p.uid for p in orig.values()))
    if len(distinct) < 2:
        raise ValueError("too few permanent instances")
    return distinct[:2], "other", "control"


def plan(role, idx, focus, label="joy14"):
    s = PANELS["dev"][idx]
    (g,) = read(folder("dev", label) / f"{role}-{s}.gz")
    if not g["won"] or len(g["bosses"]) != 2:
        raise ValueError("incomplete sample")
    choices = {i: target(b, focus) for i, b in g["bosses"].items()}
    return s, g, choices


def collect(files, role, idx, focus, first, last, label="joy14"):
    s, g, choices = plan(role, idx, focus, label)
    task = {i: data[0] for i, data in choices.items()}
    payload = dict(
        task, first=first, last=last, salt=(s << 8) + ROLES.index(role) * 128
    )
    result = subprocess.run(
        [RUNNER, *files[:2], role, str(s), "trace-eval", "-", "--draft", files[-1]],
        check=False,
        env={**os.environ, "JOY_PANEL": json.dumps(payload)},
        capture_output=True,
        timeout=480,
    )
    if result.returncode:
        raise RuntimeError(f"{role} {idx} " + result.stderr.decode()[-900:])
    if json.loads(result.stdout) != g:
        raise ValueError("factual replay drift")
    items = [json.loads(line) for line in result.stderr.splitlines()]
    for i, (uids, mechanism, path) in choices.items():
        rows = [r for r in items if str(r["id"]) == i]
        if not rows or any(r["u"] != uids for r in rows):
            raise ValueError("unmatched switch")
        for r in rows:
            r.update(mechanism=mechanism, path=path)
        print(
            role,
            idx,
            i,
            mechanism,
            path,
            "relic",
            rows[0]["eligible"],
            "rows",
            len(rows),
            flush=True,
        )
    prefix = "" if label == "joy14" else label + "-"
    dest = ROOT / f"{prefix}{role}-{idx}-{first}-{last}.gz"
    with gzip.open(dest, "wt") as f:
        json.dump(items, f, separators=(",", ":"))


def control():
    # Independent native trigger process check in the win-only development panel.
    files = actors("binary")
    config = json.loads((folder("dev", "binary") / "config.json").read_text())
    if [digest(p) for p in files] != config[2:5]:
        raise ValueError("unexpected control actor")
    collect(files, "Silent", 123, "refund", 0, 0, "binary")


def run(jobs, first, last):
    if not 0 <= first <= last <= 127:
        raise ValueError("bad stream range")
    files = actors("joy14")
    config = json.loads((folder("dev", "joy14") / "config.json").read_text())
    if [digest(p) for p in files] != config[2:5]:
        raise ValueError("unexpected actor")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = [
            pool.submit(collect, files, h, i, m, first, last)
            for h in ROLES
            for i, m in PANEL[h]
        ]
        for t in tasks:
            t.result()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--last", type=int, default=2)
    cli.add_argument("--control", action="store_true")
    args = cli.parse_args()
    if args.control:
        control()
    else:
        run(args.jobs, args.first, args.last)
