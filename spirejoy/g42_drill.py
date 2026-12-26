"""Fixed, self-generated starts. Only resampled combat under the current policy enters PPO."""

import json
import os
import subprocess
from collections import Counter

from g26_eval import STREAM
from g32_rollout import centered
from g39_bank import last_boss
from g39_build import BIN
from g42_bank import PRE
from g42_config import TRIALS
from joyrm.hard35 import damage
from v9_data import decode


def targets(wins, totals):
    if any(wins):
        return wins
    # Bounded within-state order statistic. No magnitude comparison across encounters.
    return [
        0.5 * sum((x > y) - (x < y) for y in totals) / (len(totals) - 1) for x in totals
    ]


def drill(job, *, evaluation=False):
    current, h, s, side = job
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(PRE / "edges.json"),
        SPIRE_REHEARSE=str(TRIALS + 1),
        SPIRE_VISITOR39=str(current),
        SPIRE_SIDE32=str(side),
        VECLIB_MAXIMUM_THREADS="1",
    )
    g = json.loads(
        subprocess.check_output(
            [BIN, PRE / "build.e2ew", PRE / "combat.e2ew", h, str(s), "cal", "-"],
            env=env,
            timeout=180,
        )
    )
    key, b = last_boss(g)
    trials = g["practice"][key]
    if (
        len(g["practice"]) != 1
        or len(trials) != TRIALS + 1
        or trials[0][2:] != [b["cleared"], b["events"], b["observed"]]
    ):
        raise ValueError("unverified opening")
    rows = list(decode(side))
    side.unlink()
    if any(r["index"] != j or not r["is_combat"] for j, r in enumerate(rows)):
        raise ValueError("incorrect combat rows")
    cursor = 0
    for start, end, *_ in trials:
        if start != cursor or end <= start or end > len(rows):
            raise ValueError("missing sampled actions")
        cursor = end
    if cursor != len(rows):
        raise ValueError("trailing decisions")
    trials = trials[1:]
    wins = [int(t[2]) for t in trials]
    ds = [damage({"events": v[3], "observed": v[4], "boss": b["boss"]}) for v in trials]
    adv = centered(targets(wins, ds))
    used = [
        (r, a)
        for t, a in zip(trials, adv, strict=True)
        if a
        for r in rows[t[0] : t[1]]
        if r["n_classes"] > 1
    ]
    if evaluation:
        from joyrm.settled30 import credit, scalar, window

        scores = []
        for t in trials:
            obs = {"events": t[3], "observed": t[4], "boss": b["boss"]}
            scores.append(scalar(credit(obs, limit=window(obs, True))[0]))
        return {
            "opening": s,
            "wins": sum(wins),
            "damage": sum(ds) / len(ds),
            "joy": sum(scores) / len(scores),
            "any": int(any(wins)),
            "parent": int(b["cleared"]),
        }
    return used, Counter(
        starts=1,
        attempts=len(wins),
        success=sum(wins),
        mixed=int(len(set(wins)) == 2),
        failed_signal=int(not any(wins) and any(adv)),
        damage=sum(ds),
        used=len(used),
    )
