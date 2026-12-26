"""Repeat an interrupted run deterministically. Withhold an entire censored menu."""

import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Lock

from g34_rollout import BIN, collect
from g36_design import OUT
from v8_collect import digest

CENSORED = []
MUTEX = Lock()


def check(g, forks):
    i, act, _, _, n = forks[0]["fork"]
    if [x["fork"] for x in forks] != [
        [i, act, t, a, n] for t in range(3) for a in range(n)
    ]:
        raise ValueError("unmatched sweep")
    (pick,) = [r for r in g["picks"] if r[-1] == i]
    fact = forks[pick[3]]
    if (
        "cap" in g
        or "cap" in fact
        or any(g[k] != fact[k] for k in ("bosses", "deck", "won", "floor"))
    ):
        raise ValueError("factual mismatch")
    limited = [x for x in forks if "cap" in x]
    if not limited or any(x["cap"][0] != "turns" for x in limited):
        raise ValueError("unexplained failure")
    return {
        "options": n,
        "branches": len(forks),
        "turn_caps": len(limited),
        "completed_wins": sum(int(x["won"]) for x in forks if "cap" not in x),
    }


def guarded(policy, hero, opening, stream, path, sweep, rehearse, *, full):
    args = policy, hero, opening, stream, path
    try:
        return collect(*args, sweep, rehearse, full=full)
    except ValueError as exc:
        if not sweep or rehearse or str(exc) != "factual mismatch or capped branch":
            raise
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(stream),
        SPIRE_RELATION=str(policy / "edges.json"),
        SPIRE_COMBAT_PANEL="1",
        SPIRE_HARD30="1",
        SPIRE_REHEARSE="0",
    )
    for v in ("SPIRE_VERIFY32", "SPIRE_RETRY34"):
        env.pop(v, None)
    cmd = [BIN, policy / "build.e2ew", policy / "combat.e2ew", hero, str(opening)]
    g, *forks = map(
        json.loads,
        subprocess.check_output(
            [*cmd, "sweep", path], env=env, timeout=180
        ).splitlines(),
    )
    before = digest(path)
    path.unlink()
    c = check(g, forks)
    natural = json.loads(
        subprocess.check_output([*cmd, "trace-cal", path], env=env, timeout=180)
    )
    if any(
        natural[k] != g[k]
        for k in ("bosses", "deck", "won", "floor", "picks", "combat_panel", "kg")
    ):
        raise ValueError("different underlying game")
    path.unlink()
    result = collect(*args, False, False, full=full)
    with MUTEX:
        CENSORED.append({**c, "hero": hero, "input": before})
    return result


def main(arm, workers):
    import g36_train as trainer

    source = digest(Path(__file__))
    trainer.collect = guarded
    trainer.train(arm, workers)
    previous = OUT / (arm + "-interrupted")
    matched = 0
    if previous.exists():
        history = (OUT / arm / "history.jsonl").read_text().splitlines()
        for i, row in enumerate((previous / "history.jsonl").read_text().splitlines()):
            x, y = map(json.loads, (row, history[i]))
            x.pop("seconds")
            y.pop("seconds")
            if x != y:
                raise ValueError("training replay diverged")
            matched += 1
        if (
            trainer.identity(previous / "current")
            != json.loads(history[matched])["start"]
        ):
            raise ValueError("failed to restore exact policy")
    if digest(Path(__file__)) != source:
        raise ValueError("changed censoring rule")
    (OUT / arm / "recovery.json").write_text(
        json.dumps({"source": source, "matched": matched, "withheld": CENSORED})
    )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
