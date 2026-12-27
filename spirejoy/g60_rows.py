"""Fresh paired PPO. The finite search offset is fixed before sampling and replayed."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_model import Scratch
from g27_graph import COEFS
from g53_screen import execute
from g56_policy import SEED, offset
from g60_pilot import TEMP, configure
from joyrm.combat60 import outcomes
from joyrm.settled30 import evaluate
from v9_data import decode


class Fresh(Scratch):
    mode = "unit"

    def forward(self, b, edge):
        c, d, o = TEMP[self.mode]
        z = self.logits(b, edge)
        if b.is_combat.all():
            return z / c
        return z / torch.where(b.dtype[:, None] == 10, d, o)

    def logits(self, b, edge):
        # The first float slot transports the fixed bonus in combat only.
        # Real graph features are present exclusively in noncombat batches.
        if b.is_combat.all():
            return super().forward(b, torch.zeros_like(edge)) + edge[..., 0]
        return super().forward(b, edge)


def collect(task):
    folder, h, s, stream, plan, sweep = task
    with TemporaryDirectory(dir=folder) as tmp:
        p = Path(tmp) / "roll.bin"
        cmd, env = configure(folder, h, s, stream, plan)
        cmd[5:7] = ["sweep" if sweep else "trace-cal", p]
        if sweep:
            env.update(SPIRE_FORK53=sweep, SPIRE_REPS53="1")
        if s == 160100000:
            env["SPIRE_CHECK51"] = "1"
        g, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
        if any(
            x["practice"] or x["retry"] or ("cap" in x and x["cap"][0] != "turns")
            for x in [g, *arms]
        ):
            raise ValueError("invalid rollout")
        meta = dict(
            hero=h,
            battles=outcomes(g),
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
                row["fight"] = probe[1]
                if meta["battles"][row["fight"]][0] != probe[4]:
                    raise ValueError("wrong encounter")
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
            if row["is_combat"]:
                f = row["fight"]
                for v, arm in zip(row["branches"], arms, strict=True):
                    seq = outcomes(arm)
                    if (
                        seq[:f] != meta["battles"][:f]
                        or seq[f][:2] != meta["battles"][f][:2]
                    ):
                        raise ValueError("wrong local target")
                    v["local"] = int(seq[f][-1])
        meta["branch_cap"] = sum("cap" in x for x in arms)
        return meta, items


def policy(mode="unit"):
    model = Fresh(SEED)
    model.mode = mode
    model.edges.requires_grad_(False)
    model.edges.copy_(torch.tensor(COEFS["strong"]))
    return model
