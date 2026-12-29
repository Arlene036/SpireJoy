"""Replay combat roots on four native continuations. Keep extra streams out of PPO."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from g53_screen import execute
from g55_bank import offset as first_battle
from g76_play import configured
from g86_collect import battle_label
from g86_collect import rollout as first


def rollout(job):
    meta, rows = first(job)
    folder, h, s, stream, cut, sweep, phase, horizon, mode = job
    if not sweep or phase not in ("lead1", "lead2"):
        return meta, rows
    if sweep != "1,2":
        raise ValueError("wrong fork")
    row = rows[0]
    j, n, idx = len(cut), row["n_classes"], row["a"]
    cmd, env = configured(folder, h, s, stream, horizon, mode)
    env.update(
        SPIRE_TRAIL54="1",
        SPIRE_PREFIX62=json.dumps(cut, separators=(",", ":")),
        SPIRE_FORK53=sweep,
        SPIRE_REPS53="4",
    )
    with TemporaryDirectory(dir=folder) as tmp:
        cmd[5:7] = ["sweep", Path(tmp) / "repeat.bin", str(j)]
        g, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
    start = first_battle(g, j, True)
    act = int(phase[-1])
    if (
        g["trace54"][:j] != cut
        or g["restart62"] != j
        or g["trace54"][j] != [row["dtype"], idx, n]
        or any(g[t] != arms[idx][t] for t in ("won", "floor", "bosses", "deck"))
        or any(
            x["practice"] or x["retry"] or ("cap" in x and x["cap"][0] != "turns")
            for x in [g, *arms]
        )
        or [a["fork"] for a in arms]
        != [[j, act, r, i, n] for r in range(4) for i in range(n)]
        or any(
            a["restart62"]
            or a["bosses"][str(start)]["act"] != act
            or any(a["bosses"][str(i)] != g["bosses"][str(i)] for i in range(start))
            for a in arms
        )
    ):
        raise ValueError("changed combat fork")
    labels = [battle_label(a, start) for a in arms]
    if labels[:n] != [a["streams"][0]["next_clear"] for a in row["branches"]] or any(
        x["won"] != a["won"] for x, a in zip(row["branches"], arms[:n], strict=True)
    ):
        raise ValueError("stream zero mismatch")
    meta["paired"] = [labels[i : i + n] for i in range(0, 4 * n, n)]
    meta["room"] = g["bosses"][str(start)]["room"]
    return meta, rows
