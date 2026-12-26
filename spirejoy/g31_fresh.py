"""A terminal-only replication with random initialization and fixed reward scale."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g26_model import SEED, Scratch
from g26_train import checkpoint
from g27_graph import COEFS
from g27_train import pack, update
from g30_build import BIN
from g31_rollout import BASE, OUT, STEPS
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

ROOT = OUT / "fresh"


def collect(
    policy, hero, opening, stream, rows=None, sweep=False, graph=True, *, full=False
):
    if sweep and rows is None:
        raise ValueError("sweep needs a trace")
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(stream),
        SPIRE_RELATION=str(policy / ("edges.json" if graph else "off.json")),
    )
    env.pop("SPIRE_COMBAT_PANEL", None)
    mode = "sweep" if sweep else "trace-cal" if rows else "cal"
    blob = subprocess.check_output(
        [
            BIN,
            policy / "build.e2ew",
            policy / "combat.e2ew",
            hero,
            str(opening),
            mode,
            rows or "-",
        ],
        env=env,
        timeout=180,
    )
    first, *forks = map(json.loads, blob.splitlines())
    record = dict(
        hero=hero,
        opening=opening,
        stream=stream,
        floor=first["floor"],
        cap=int("cap" in first),
        steps=first["end"],
        **evaluate(first, full=full),
    )
    if rows is None:
        return record, first
    dense = []
    graph_rows = {r[0]: r[4] for r in first["kg"]}
    for r in decode(rows):
        if r["index"] >= first["end"]:
            raise ValueError("suffix in PPO data")
        if r["dtype"] == 10:
            r["edge"] = graph_rows[r["index"]]
        if r["n_classes"] > 1 and (r["sample"] or "edge" in r):
            dense.append(r)
    rows.unlink()
    if bool(forks) != bool(first["picks"] and sweep):
        raise ValueError("menu not swept")
    if forks:
        index, act, _, _, n = forks[0]["fork"]
        if [g["fork"] for g in forks] != [[index, act, 0, a, n] for a in range(n)]:
            raise ValueError("incomplete action coverage")
        if n > 1:
            (r,) = [r for r in dense if r["index"] == index]
            if "edge" not in r or n != r["n_classes"]:
                raise ValueError("action count mismatch")
            r["branches"] = [evaluate(g, full=full) for g in forks]
    return record, dense


def suppress_victory(episodes):
    # pack uses the same 0.5 factor in both phases. Logged outcomes remain intact.
    return [
        (
            dict(r, won=0),
            [
                dict(row, branches=[dict(b, won=0) for b in row["branches"]])
                if "branches" in row
                else row
                for row in rows
            ],
        )
        for r, rows in episodes
    ]


def advantage_changes(a, b):
    x, _ = pack(a, "joint")
    y, _ = pack(b, "joint")
    return sum(int((p[7] != q[7]).sum()) for p, q in zip(x, y, strict=True))


def sources():
    return {
        str(f): digest(Path(f))
        for f in (
            "GRAPH31_FRESH.md",
            "g31_fresh.py",
            "g26_model.py",
            "g27_train.py",
            "joyrm/scratch27.py",
            "joyrm/settled30.py",
            "v9_score.py",
            BIN,
        )
    }


def train(workers):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = Scratch(seed=SEED)
    net.edges.requires_grad_(False)
    net.edges.copy_(torch.tensor(COEFS["strong"]))
    ROOT.mkdir(parents=True, exist_ok=False)
    original = checkpoint(net, ROOT / "step0")
    start = sources()
    (ROOT / "protocol.json").write_text(
        json.dumps({"initial": original, "source": start})
    )
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    with ThreadPoolExecutor(workers) as pool, (ROOT / "history.jsonl").open("x") as log:
        for i in range(STEPS):
            folder = ROOT / "current"
            sig = net.export(folder)
            jobs = [
                (
                    folder,
                    h,
                    BASE + 8 * i + n,
                    s,
                    ROOT / f"{n}-{h}-{s}.bin",
                    s == 1 and n % 2 == 0,
                )
                for n in range(8)
                for h in HEROES
                for s in (1, 2)
            ]
            episodes = list(pool.map(lambda x: collect(*x), jobs))
            muted = suppress_victory(episodes)
            changed = advantage_changes(muted, episodes)
            pre = i < STEPS // 2
            stats = update(net, opt, muted if pre else episodes, "joint")
            cells = {
                h: {
                    k: sum(r[k] for r, _ in episodes if r["hero"] == h)
                    for k in ("won", "floor", "joy", "acts", "cap")
                }
                for h in HEROES
            }
            branch_wins = sum(
                b["won"]
                for _, rows in episodes
                for row in rows
                for b in row.get("branches", [])
            )
            info = dict(
                step=i + 1,
                start=sig,
                pre=pre,
                cells=cells,
                changed=changed,
                branch_wins=branch_wins,
                **stats,
            )
            print(json.dumps(info, allow_nan=False), file=log, flush=True)
            if (i + 1) % 16 == 0:
                checkpoint(net, ROOT / f"step{i + 1}")
            print(
                i + 1,
                pre,
                changed,
                [x["floor"] / 16 for x in cells.values()],
                flush=True,
            )
    if start != sources():
        raise ValueError("changed training inputs")
    (ROOT / "complete.json").write_text(json.dumps(identity(ROOT / f"step{STEPS}")))


if __name__ == "__main__":
    train(int(sys.argv[1]))
