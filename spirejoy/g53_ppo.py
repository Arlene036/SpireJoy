"""Joint terminal PPO with matched route policy, with and without graph input."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, encode, identity
from g26_train import checkpoint
from g27_train import update
from g52_play import BASE as OLD
from g52_ppo import Policy
from g53_runner import BIN
from g53_screen import BASE, command
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

START = 146700000
STEPS = 64
INIT = {"edge": OLD / "internal", "plain": BASE / "without"}


def signature(k):
    init = INIT[k]
    meta = json.loads((init / "training.json").read_text())
    nav = BASE / "progress"
    if (
        meta["weights"] != identity(init)
        or meta["tensor"] != digest(init / "scratch.pt")
        or json.loads((nav / "training.json").read_text())["weights"] != identity(nav)
    ):
        raise ValueError("changed init or route")
    return {
        "init": meta["tensor"],
        "map": identity(nav),
        "runner": digest(BIN),
        "code": {
            k: digest(Path(k))
            for k in (
                "g53_ppo.py",
                "g52_ppo.py",
                "g53_runner.py",
                "g53_screen.py",
                "g27_train.py",
                "joyrm/settled30.py",
            )
        },
    }


def rollout(job):
    h, s, t, sweep, current, use_edge = job
    p = current / f"{h}-{s}-{t}.bin"
    cmd, env = command(
        h, s, name="split52", mode="sweep" if sweep else "trace-cal", dst=p
    )
    env.update(
        SPIRE_STREAM=str(t),
        SPIRE_NAV53=str(BASE / "progress/build.e2ew"),
        SPIRE_KIND53="9",
    )
    if not use_edge:
        env["SPIRE_ZERO45"] = "1"
    cmd[2], cmd[-1] = current / "combat.e2ew", current / "build.e2ew"
    env["SPIRE_RELATION"] = str(current / "edges.json")
    g, *runs = map(
        json.loads, subprocess.check_output(cmd, env=env, timeout=180).splitlines()
    )
    if (
        "cap" in g
        or g["retry"]
        or g["practice"]
        or g["probes51"]
        or bool(runs) != bool(sweep and any(len(x[2]) > 1 for x in g["picks"]))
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


def train(k, n):
    stamp = signature(k)
    use_edge = k == "edge"
    net = Policy(use_edge)
    net.load_state_dict(torch.load(INIT[k] / "scratch.pt", weights_only=True))
    if bool(net.link.count_nonzero()) != use_edge or net.edges.count_nonzero():
        raise ValueError("edge intervention")
    current = BASE / k / "current"
    opt = torch.optim.Adam(net.parameters(), lr=0.00025, eps=1e-6)
    history = []
    with ThreadPoolExecutor(n) as pool:
        for i in range(STEPS):
            start = net.export(current)
            jobs = [
                (h, START + 8 * i + j, t, t == 1 and j % 4 == 0, current, use_edge)
                for j in range(8)
                for h in HEROES
                for t in (1, 2)
            ]
            episodes = list(pool.map(rollout, jobs))
            stats = update(net, opt, episodes, "joint")
            rec = dict(
                stats,
                start=start,
                step=i + 1,
                wins=sum(x["won"] for x, _ in episodes),
                act1=sum(x["acts"] > 0 for x, _ in episodes),
                mean_j=sum(x["joy"] for x, _ in episodes) / 32,
                link_norm=net.link.detach().norm().item(),
            )
            history.append(rec)
            if i % 4 == 3 or i == 0:
                print(
                    k,
                    i + 1,
                    rec["wins"],
                    rec["mean_j"],
                    rec["act1"],
                    rec["maxerr"],
                    flush=True,
                )
            (current / "progress.json").write_text(encode(history))
    if stamp != signature(k):
        raise ValueError("source changed")
    dst = BASE / k
    rec = {
        "key": k,
        "source": stamp,
        "history": history,
        "weights": checkpoint(net, dst),
        "tensor": digest(dst / "scratch.pt"),
    }
    (dst / "training.json").write_text(encode(rec))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for k in sys.argv[2:]:
        train(k, int(sys.argv[1]))
