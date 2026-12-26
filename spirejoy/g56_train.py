"""Fresh paired PPO. The finite search offset is fixed before sampling and replayed."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import Scratch
from g26_train import checkpoint
from g27_graph import COEFS
from g27_train import update
from g31_fresh import suppress_victory
from g53_screen import execute
from g56_policy import ARMS, BASE, MID, SEED, START, STEPS, hashes, offset, path, setup
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode


class Fresh(Scratch):
    def forward(self, b, edge):
        # The first float slot transports the fixed bonus in combat only.
        # Real graph features are present exclusively in noncombat batches.
        if b.is_combat.all():
            return super().forward(b, torch.zeros_like(edge)) + edge[..., 0]
        return super().forward(b, edge)


def collect(task):
    folder, h, s, stream, plan, sweep = task
    with TemporaryDirectory(dir=folder) as tmp:
        p = Path(tmp) / "roll.bin"
        cmd, env = setup(folder, h, s, stream, plan)
        cmd[5:7] = ["sweep" if sweep else "trace-cal", p]
        if sweep:
            env.update(SPIRE_FORK53=sweep, SPIRE_REPS53="1")
        if s == START:
            env["SPIRE_CHECK51"] = "1"
        g, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
        if any(
            x["practice"] or x["retry"] or ("cap" in x and x["cap"][0] != "turns")
            for x in [g, *arms]
        ):
            raise ValueError("invalid rollout")
        meta = dict(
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
            if ix >= g["end"]:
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
                [j, act, 0, i, n] for i in range(n)
            ]:
                raise ValueError("missing alternative")
            if any(
                arms[row["a"]][k] != g[k] for k in ("bosses", "floor", "deck", "won")
            ):
                raise ValueError("missed factual")
            row["branches"] = [evaluate(a, full=True) for a in arms]
        meta["branch_cap"] = sum("cap" in x for x in arms)
        return meta, items


def policy():
    model = Fresh(SEED)
    model.edges.requires_grad_(False)
    model.edges.copy_(torch.tensor(COEFS["strong"]))
    return model


def run(arm, n, smoke=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = hashes()
    root = BASE / arm
    if smoke:
        root = BASE / "smoke"
    root.mkdir(parents=True, exist_ok=smoke)
    actor = policy()
    opt = torch.optim.Adam(
        [p for p in actor.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    weights = {"0": checkpoint(actor, root / "step0")}
    steps = []
    with ThreadPoolExecutor(n) as pool, (root / "train.jsonl").open("w") as log:
        for i in range(2 if smoke else STEPS):
            folder = root / "current"
            initial = actor.export(folder)
            stage = "win" if arm == "victory" else "pre" if i < MID else "joint"
            tasks = [
                (
                    folder,
                    h,
                    (152099000 if smoke else START) + 8 * i + j,
                    stream,
                    ARMS[arm],
                    {0: "10", 2: "1,2"}.get(j % 4) if stream == 1 else None,
                )
                for j in range(8)
                for h in HEROES
                for stream in (1, 2)
            ]
            data = list(pool.map(collect, tasks))
            used = suppress_victory(data) if stage == "pre" else data
            stats = update(actor, opt, used, "win" if stage == "win" else "joint")
            extra = Counter()
            for r, rows in data:
                for row in rows:
                    if "branches" in row:
                        label = "combat" if row["is_combat"] else "draft"
                        extra[label] += 1
                        extra[label + "_actions"] += len(row["branches"])
                        extra["branch_wins"] += sum(x["won"] for x in row["branches"])
            cells = {
                h: {
                    k: sum(x[k] for x, _ in data if x["hero"] == h)
                    for k in ("floor", "won", "acts", "joy", "cap", "branch_cap")
                }
                for h in HEROES
            }
            record = dict(
                step=i + 1,
                source=initial,
                phase=stage,
                cells=cells,
                counts=extra,
                **stats,
            )
            steps.append(record)
            print(encode(record), file=log, flush=True)
            if i + 1 in (MID, STEPS):
                weights[str(i + 1)] = checkpoint(actor, path(arm, i + 1))
            if i % 8 == 7 or i == 0 or smoke:
                print(
                    arm,
                    i + 1,
                    stage,
                    [round(v["floor"] / 16, 2) for v in cells.values()],
                    stats["maxerr"],
                    stats["steps"],
                    flush=True,
                )
    if hashes() != source:
        raise ValueError("training source changed")
    out = {
        "arm": arm,
        "seed": SEED,
        "plan": ARMS[arm],
        "source": source,
        "weights": weights,
        "tensors": {k: digest(root / ("step" + k) / "scratch.pt") for k in weights},
        "history": digest(root / "train.jsonl"),
        "steps": len(steps),
    }
    (root / "training.json").write_text(encode(out))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), "smoke" in sys.argv[3:])
