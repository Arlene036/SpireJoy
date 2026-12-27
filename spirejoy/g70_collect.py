"""Full terminal J and W. Only choices after restart enter the learner."""

import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np

from g53_screen import execute
from g56_policy import offset
from g70_play import configured
from joyrm.settled30 import evaluate
from v9_data import decode


def combine(raw, n, average):
    if n < 2 or not raw or len(raw) % n:
        raise ValueError("incomplete repeats")
    if not average or len(raw) == n:
        return raw[:n]
    # Only the linear terminal rewards W and (J+W)/2 are consumed.
    return [
        {k: fmean(x[k] for x in raw[i::n]) for k in ("joy", "won", "cleared", "acts")}
        for i in range(n)
    ]


def collect(task):
    folder, h, s, stream, cut, sweep, phase, horizon, mode, average = task
    reps = 5 if sweep and phase in ("last", "earlier") else 1
    outcomes = []
    with TemporaryDirectory(dir=folder) as tmp:
        p = Path(tmp) / "roll.bin"
        cmd, env = configured(folder, h, s, stream, horizon, mode)
        env["SPIRE_PREFIX62"] = json.dumps(cut, separators=(",", ":"))
        cmd[5:7] = ["sweep" if sweep else "trace-cal", p]
        env["SPIRE_TRAIL54"] = "1"
        if sweep:
            env.update(SPIRE_FORK53=sweep, SPIRE_REPS53=str(reps))
            if reps > 1:
                cmd.insert(7, str(len(cut)))
        if stream == 7067048:
            env["SPIRE_CHECK51"] = "1"
        g, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
        if any(
            x["practice"] or x["retry"] or ("cap" in x and x["cap"][0] != "turns")
            for x in [g, *arms]
        ):
            raise ValueError("invalid rollout")
        if (
            g["trace54"][: len(cut)] != cut
            or len(g["trace54"]) != g["end"]
            or g["restart62"] != len(cut)
            or any(a["restart62"] for a in arms)
        ):
            raise ValueError("unexpected restart")
        meta = dict(
            kind=phase,
            restart=len(cut),
            hero=h,
            opening=s,
            stream=stream,
            floor=g["floor"],
            cap=int("cap" in g),
            **evaluate(g, full=True),
        )
        probes = {b[0]: b for b in g["probes51"]}
        graph = {b[0]: b[4] for b in g["kg"]}
        items = []
        for row in decode(p):
            ix = row["index"]
            if not len(cut) <= ix < g["end"]:
                raise ValueError("suffix in trajectory")
            if row["n_classes"] < 2:
                continue
            if row["is_combat"]:
                probe = probes.pop(ix)
                if probe[3] != row["dtype"] or probe[6:] != [None, None]:
                    raise ValueError("not sampled")
                bonus = offset(probe[5])
                buff = np.zeros((row["n_classes"], 10), np.float32)
                buff[:, 0] = bonus
                row["edge"] = buff
            elif row["dtype"] == 10:
                row["edge"] = graph[ix]
            items.append(row)
        if len(items) != sum(int(v > 1) for _, _, v in g["trace54"][len(cut) :]):
            raise ValueError("censored choice rows")
        if probes:
            raise ValueError("missing probes")
        if bool(arms) != bool(
            sweep and any(str(x["dtype"]) in sweep.split(",") for x in items)
        ):
            raise ValueError("missing menu")
        if arms:
            j, act, _, _, n = arms[0]["fork"]
            (row,) = [x for x in items if x["index"] == j]
            if row["n_classes"] != n or [x["fork"] for x in arms] != [
                [j, act, u, i, n] for u in range(reps) for i in range(n)
            ]:
                raise ValueError("missing alternative")
            if any(
                arms[row["a"]][k] != g[k] for k in ("bosses", "floor", "deck", "won")
            ):
                raise ValueError("missed factual")
            raw = [evaluate(a, full=True) for a in arms]
            outcomes = combine(raw, n, average)
            row["branches"] = outcomes
            if reps > 1:
                if j != len(cut) or row["dtype"] != 10:
                    raise ValueError("wrong draft")
                meta["multi"] = dict(
                    hero=h,
                    opening=s,
                    phase=phase,
                    stream=stream,
                    index=j,
                    n=n,
                    chosen=row["a"],
                    **{
                        k: [
                            [x[k] for x in raw[u * n : (u + 1) * n]]
                            for u in range(reps)
                        ]
                        for k in ("joy", "won")
                    },
                )
        if reps > 1 and "multi" not in meta:
            raise ValueError("missing targeted menu")
        meta["branch_cap"] = sum("cap" in x for x in arms)
        meta["fork_wins"] = sum(x["won"] for x in outcomes)
        meta["fork_type"] = (
            ("combat" if row["is_combat"] else "draft") if arms else None
        )
        meta["fork_varies"] = len({x["won"] for x in outcomes}) > 1
        return meta, items
