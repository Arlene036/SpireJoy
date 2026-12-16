"""Check observed discard/auto-play sequences on archived Master Planner runs."""

import json
import os
import subprocess
from collections import Counter

from v2_engine_probe import FOCUS, measure
from v2_env import ROOT, load
from v2_signal import V, opt
from v3_data import TEST, D


def replay(d):
    proc = subprocess.run(
        ["target/release/examples/review_replay"],
        input=json.dumps(dict(d, inspect_events=True)),
        text=True,
        capture_output=True,
        check=False,
        env=dict(os.environ, STS2_COMBAT_LOG="1"),
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1000:])
    log = [x for x in map(json.loads, proc.stdout.splitlines()) if "events" in x]
    assert len(log) == len(d["trace"])
    return log


def audit(folder, seeds=TEST):
    out = Counter(
        dict.fromkeys(
            [
                "picked_runs",
                "played_runs",
                "activated_runs",
                "wins_with_activation",
                "boss_activation_wins",
                "observed_auto_events",
                "basic_defend_events",
            ],
            0,
        )
    )
    for s in seeds:
        d = load(folder / f"Silent-{s}.gz")
        start = next(
            (
                p["seen"]
                for p in d["path"]
                if p["type"] == 10
                and p["kinds"][p["selected"]] == 17
                and V[opt(p, p["selected"])][1] == FOCUS
            ),
            None,
        )
        if start is None:
            continue
        out["picked_runs"] += 1
        trace = d["trace"]
        plays = [
            i
            for i, r in enumerate(trace)
            if i >= start and r[6] == "play" and r[4] == FOCUS
        ]
        if not plays:
            continue
        out["played_runs"] += 1
        log = replay(d)
        # Exclude observations before a play and transfers between fights.
        active = set()
        for i, (r, e) in enumerate(zip(trace, log, strict=True)):
            if i in plays:
                active.add(r[0])
            if r[0] not in active or i in plays and not e["n"]:
                e["granted"] = []
        hits = measure(dict(d, evidence=log))["auto"]
        print(s, d["outcome"], len(plays), hits)
        boss = {r[10] for r in trace if r[1] == "boss" and r[8] == 3}
        out["observed_auto_events"] += len(hits)
        out["basic_defend_events"] += sum(card == "DEFENDSILENT" for _, _, card in hits)
        out["activated_runs"] += bool(hits)
        out["wins_with_activation"] += bool(hits) and d["outcome"] == "won"
        out["boss_activation_wins"] += (
            any(f in boss for f, _, _ in hits) and d["outcome"] == "won"
        )
    return dict(out)


if __name__ == "__main__":
    import sys

    if "--upside" in sys.argv:
        from v3_confirm import BASE, CAND, CONFIRM

        counters = {"v2": audit(BASE, CONFIRM), "v3": audit(CAND, CONFIRM)}
        file = "upside-replay.json"
    else:
        counters = {"v2": audit(ROOT / "test_blend"), "v3": audit(D / "credit/test")}
        file = "replay-test.json"
    print(counters)
    (D / file).write_text(json.dumps(counters, indent=2))
