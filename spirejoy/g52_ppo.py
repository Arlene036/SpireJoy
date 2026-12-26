"""Extra joint PPO after controlled rehearsal, with the exact deployment distribution."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import torch

from g26_eval import HEROES, encode
from g27_train import update
from g39_model import Context
from g52_play import BASE, lock, setup
from g52_train import save
from joyrm.settled30 import evaluate
from v9_data import decode

START = 145100000
STEPS = 64
CURRENT = BASE / "live"


class Policy(Context):
    def forward(self, b, edge):
        z = super().forward(b, edge)
        if b.is_combat.all():
            return z / 0.45
        kind = b.cls_kind
        card = kind == 17
        # Class padding has kind 0. Neither absence of an offer nor a third
        # action type should change the actor's native categorical distribution.
        ok = (
            ((kind == 18).sum(1) == 1)
            & card.any(1)
            & ((kind == 0) | card | (kind == 18)).all(1)
        )
        shift = torch.logsumexp(z.masked_fill(~card, -1e7), 1)
        return torch.where(ok[:, None] & card, z - shift[:, None], z)


def rollout(job):
    h, s, t, sweep = job
    p = CURRENT / f"{h}-{s}-{t}.bin"
    cmd, env = setup(
        "split52", h, s, "sweep" if sweep else "trace-cal", p, t, audit=False
    )
    cmd[2], cmd[-1] = CURRENT / "combat.e2ew", CURRENT / "build.e2ew"
    env["SPIRE_RELATION"] = str(CURRENT / "edges.json")
    g, *runs = map(
        json.loads, subprocess.check_output(cmd, env=env, timeout=180).splitlines()
    )
    if (
        "cap" in g
        or g["retry"]
        or g["practice"]
        or g["probes51"]
        or bool(runs) != bool(sweep and g["picks"])
    ):
        raise ValueError("incomplete rollout")
    v = dict(evaluate(g, full=True), hero=h, opening=s, stream=t, floor=g["floor"])
    kg = {x[0]: x[4] for x in g["kg"]}
    rows = []
    for r in decode(p):
        if r["index"] >= g["end"]:
            raise ValueError("suffix")
        if r["n_classes"] == 1:
            continue
        if r["dtype"] == 10:
            r["edge"] = kg[r["index"]]
        elif not r["is_combat"]:
            continue
        rows.append(r)
    p.unlink()
    if runs:
        i, act, _, _, n = runs[0]["fork"]
        a = next(x[3] for x in g["picks"] if x[4] == i)
        if (
            [x["fork"] for x in runs]
            != [[i, act, j, m, n] for j in range(3) for m in range(n)]
            or any("cap" in x for x in runs)
            or any(g[k] != runs[a][k] for k in ("floor", "won", "bosses", "deck"))
        ):
            raise ValueError("unpaired sweep")
        if n > 1:
            r = next(x for x in rows if x["index"] == i)
            q = [evaluate(x, full=True) for x in runs]
            r["branches"] = [
                {
                    k: sum(x[k] for x in q[j::n]) / 3
                    for k in ("joy", "won", "cleared", "acts")
                }
                for j in range(n)
            ]
    return v, rows


def main(n):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = lock("split52")
    policy = Policy(True)
    policy.load_state_dict(torch.load(BASE / "split/scratch.pt", weights_only=True))
    opt = torch.optim.Adam(policy.parameters(), lr=0.00025, eps=1e-6)
    history = []
    with ThreadPoolExecutor(n) as pool:
        for i in range(STEPS):
            start = policy.export(CURRENT)
            jobs = [
                (h, START + 8 * i + k, t, t == 1 and k % 4 == 0)
                for k in range(8)
                for h in HEROES
                for t in (1, 2)
            ]
            episodes = list(pool.map(rollout, jobs))
            stats = update(policy, opt, episodes, "joint")
            rec = dict(
                stats,
                start=start,
                step=i + 1,
                wins=sum(x["won"] for x, _ in episodes),
                mean_j=sum(x["joy"] for x, _ in episodes) / 32,
                act1=sum(x["acts"] > 0 for x, _ in episodes),
            )
            history.append(rec)
            if i % 4 == 3 or not i:
                print(
                    i + 1,
                    rec["wins"],
                    rec["mean_j"],
                    rec["act1"],
                    rec["maxerr"],
                    flush=True,
                )
            (CURRENT / "progress.json").write_text(encode(history))
    save(
        policy,
        "tuned",
        history,
        {
            "pre": json.loads((BASE / "split/training.json").read_text())["source"][
                "pre"
            ],
            "source": source,
            "ppo": __file__.split("/")[-1],
        },
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
