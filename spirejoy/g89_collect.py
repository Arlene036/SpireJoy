"""Keep assisted and independent suffixes paired for both streams and forks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g53_screen import execute
from g55_bank import offset as first_battle
from g56_policy import offset
from g71_credit import engine
from g76_play import configured
from g82_schedule import tasks as paired_tasks
from g83_policy import DRAFT, RESTORED
from joyrm.settled30 import evaluate
from v9_data import decode


def battle_label(a, start):
    battle = a["bosses"].get(str(start))
    if battle is None or "cap" in a:
        return None
    return int(battle["cleared"])


def local(g, start):
    fights = g["bosses"]
    if not 0 <= start <= len(fights):
        raise ValueError("unknown boundary")
    return (
        1.0
        if g["won"]
        else sum(
            fights[str(i)]["cleared"] for i in range(start, min(start + 3, len(fights)))
        )
        / 3
    )


def aggregate(options):
    if len(options) not in (1, 4):
        raise ValueError("missing returns")
    return {
        **{
            k: sum(x[k] for x in options) / len(options)
            for k in ("won", "joy", "cleared", "acts", "local")
        },
        "streams": options,
    }


def collect(task):
    folder, h, s, stream, cut, sweep, phase, horizon, mode = task
    reps = 4 if horizon != "one" and sweep == "10" else 1
    with TemporaryDirectory(dir=folder) as tmp:
        p = Path(tmp) / "roll.bin"
        raw = horizon == "raw"
        cmd, env = configured(folder, h, s, stream, "block" if raw else horizon, mode)
        if raw:
            env["SPIRE_BLIND51"] = "0,4,30,110,130,150,33,4"
        env["SPIRE_PREFIX62"] = json.dumps(cut, separators=(",", ":"))
        cmd[5:7] = ["sweep" if sweep else "trace-cal", p]
        env["SPIRE_TRAIL54"] = "1"
        if sweep:
            env.update(SPIRE_FORK53=sweep, SPIRE_REPS53=str(reps))
            if phase in ("second", "fight", "late", "entry"):
                cmd.insert(7, str(len(cut)))
        if stream == 7167048:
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
            raw=raw,
            restart=len(cut),
            hero=h,
            opening=s,
            stream=stream,
            floor=g["floor"],
            cap=int("cap" in g),
            **evaluate(g, full=True),
        )
        boss_start = phase in ("entry", "fight")
        if boss_start:
            first_id = first_battle(g, len(cut), True)
            boss = g["bosses"][str(first_id)]
            if boss["act"] != (1 if phase == "entry" else 2) or boss["room"] != "boss":
                raise ValueError("wrong boss")
            meta["clear"] = int(boss["cleared"])
        probes = {b[0]: b for b in g["probes51"]}
        graph = {b[0]: b[4] for b in g["kg"]}
        items = []
        for row in decode(p):
            ix = row["index"]
            if not len(cut) <= ix < g["end"]:
                raise ValueError("suffix in trajectory")
            if row["n_classes"] < 2:
                continue
            if row["is_combat"] and not raw:
                probe = probes.pop(ix)
                if probe[3] != row["dtype"] or probe[6:] != [None, None]:
                    raise ValueError("not sampled")
                if boss_start and probe[1] == first_id:
                    row["boss76"] = True
                row["solved89"] = bool(g["bosses"][str(probe[1])]["cleared"])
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
            start = first_battle(g, j, bool(row["is_combat"]))
            outcomes = []
            for a in arms:
                if any(
                    a["bosses"][str(i)] != g["bosses"][str(i)] for i in range(start)
                ):
                    raise ValueError("different pre-decision battles")
                x = evaluate(a, full=True)
                x["local"] = local(a, start)
                x["next_clear"] = battle_label(a, start)
                if row["dtype"] == 10:
                    x.update(engine(a, start))
                outcomes.append(x)
            if phase in ("second", "fight", "late", "entry") and (
                (phase != "late" and act != (1 if phase == "entry" else 2))
                or j != len(cut)
            ):
                raise ValueError("wrong restart")
            row["branches"] = [aggregate(outcomes[i::n]) for i in range(n)]
            if boss_start:
                if not row.get("boss76") or reps != 1 or start != first_id:
                    raise ValueError("incorrect boss fork")
                row["arm_clear"] = [
                    int(a["bosses"][str(start)]["cleared"]) for a in arms
                ]
                if row["arm_clear"][row["a"]] != meta["clear"]:
                    raise ValueError("missed battle")
            if row["dtype"] == 10:
                if reps != (1 if horizon == "one" else 4):
                    raise ValueError("wrong draft repetitions")
                meta["outcomes"] = {
                    "hero": h,
                    "opening": s,
                    "act": act,
                    "phase": phase,
                    "at": j,
                    "chosen": int(row["a"]),
                    "kinds": list(map(int, row["cls_kind"])),
                    "scores": list(map(float, row["logits"])),
                    "values": [
                        [
                            x[k]
                            for k in (
                                "won",
                                "joy",
                                "acts",
                                "engine",
                                "observed",
                                "local",
                            )
                        ]
                        for x in outcomes
                    ],
                    "options": n,
                }
        if phase in ("second", "fight", "late", "entry") and sweep and not arms:
            raise ValueError("missing restart sweep")
        meta["branch_cap"] = sum("cap" in x for x in arms)
        meta["fork_wins"] = sum(x["won"] for x in arms) / reps
        meta["fork_type"] = (
            ("combat" if row["is_combat"] else "draft") if arms else None
        )
        meta["fork_varies"] = (
            bool(arms) and len({x["won"] for x in row["branches"]}) > 1
        )
        return meta, items


def rollout(job):
    key = job[6]
    if (key in RESTORED) != bool(job[4]):
        raise ValueError("bad prefix")
    if key not in RESTORED:
        return collect(job)
    # 'late' in the reusable sampler pins the fork to the exact prefix end.
    meta, rows = collect((*job[:6], "late", *job[7:]))
    meta["kind"] = key
    if (
        not rows
        or rows[0]["index"] != len(job[4])
        or (job[5] and "branches" not in rows[0])
    ):
        raise ValueError("missing menu after restart")
    if key in DRAFT and "outcomes" in meta:
        y = meta["outcomes"]
        if y["act"] != {"early": 1, "middle": 2, "late": 3}[key]:
            raise ValueError("wrong draft stratum")
        y["phase"] = key
    return meta, rows


def tasks(arm, folder, plan, i):
    jobs = paired_tasks("full", folder, plan, i)
    if arm == "self":
        return jobs
    if arm not in ("full", "fade") or len(jobs) != 32:
        raise ValueError("unexpected actor or curriculum")
    k = 1 + (i - 64) // 16
    out = []
    for t, job in enumerate(jobs):
        j = t // 2
        raw = (j % 8 - (i + 3 * (j // 8))) % 8 < k
        out.append((*job[:7], "raw" if raw else job[7], job[8]))
    return out
