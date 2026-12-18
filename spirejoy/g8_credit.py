"""Which of the legal continuations does each model prefer at the same unseen roots?"""

import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from g7_forks import select
from g7_probe import prepare, scores
from g8_collect import ARMS, OUT, ROLES, read, weights, write
from g8_eval import KEYS
from g8_fit import apply
from g8_forks import DEST, RESULT, STARTS
from g8_probe import projection, wait
from g8_run import BIN, policy
from kg_report import GRAPH, Joy16RewardModel, Pulse, load_vocab, observe_run
from v9_data import decode

PUBLIC = Path("results/graph8-credit.json")


def panel(h, s, g, j):
    # Reconstruct the raw actor input. The intervention has not happened yet.
    a, b, d = weights(ARMS["gate"])
    binary = DEST / f"panel-{h}-{s}.bin"
    live = json.loads(
        subprocess.check_output(
            [BIN, a, b, h, str(s), "panel", binary, "--draft", d],
            env=dict(os.environ, SPIRE_RELATION=str(OUT / "gate/relation.json")),
        )
    )
    matched = []
    for x, p, t in zip(decode(binary), g["picks"], live["picks"], strict=True):
        if p[:4] != t[:4] or p[3] != x["a"]:
            raise ValueError("menu drift")
        matched.append(x)
    return matched[j]


def assemble():
    batch = []
    for s in STARTS:
        for h in ROLES:
            f = OUT / "gate" / f"{h}-{s}.gz"
            wait([f])
            (g,) = read(f)
            q = select(g)
            if not q:
                continue
            j, (off, on) = q
            act, _, opts, _, _ = g["picks"][j]
            r = g["kg"][j]
            kind = (
                "take"
                if opts[off][0] == 18
                else "skip"
                if opts[on][0] == 18
                else "swap"
            )
            batch.append((h, s, panel(h, s, g, j), (r[1], opts, act), kind, off, on))
    return batch


def credit(batch):
    roles = json.loads(GRAPH.read_text())["roles"]
    v = load_vocab()
    judge = Joy16RewardModel()
    wait([RESULT])
    report = json.loads(RESULT.read_text())
    meta = [(x, np.zeros_like(x["logits"])) for _, _, x, *_ in batch]
    pair = prepare(meta, [m for _, _, _, m, *_ in batch], False)
    actions = {}
    for key in KEYS:
        net, w, gate = projection(key)
        zs = scores(
            pair,
            net,
            w,
            policy(key)["scale"],
            adapt=lambda b, w, s, gate=gate: apply(b, w, gate, s),
        )
        actions[key] = [int(np.argmax(z)) for z in zs]
    result = {}
    for hero in ROLES:
        totals = {key: Counter() for key in KEYS}
        switches = {k: Counter() for k in ["take", "skip", "swap"]}
        count = 0
        for i, (h, s, _, m, kind, off, on) in enumerate(batch):
            if h != hero:
                continue
            if actions["gate"][i] != on or actions["gate_off"][i] != off:
                raise ValueError("export mismatch")
            count += 1
            options = []
            for a in range(len(m[1])):
                (q,) = read(DEST / f"{h}-{s}-{a}.gz")
                q.pop("kg")
                options.append(observe_run(q, h, "joy16", judge, Pulse(h), v, roles))
            best = max(o["reward"] for o in options)
            for key, picks in actions.items():
                x = options[picks[i]]
                totals[key].update(
                    wins=x["wins"],
                    high=x["high"],
                    reward=x["reward"],
                    regret=best - x["reward"],
                    different=int(picks[i] != off),
                )
            t = switches[kind]
            t.update(n=1)
            for label, a in [("off", off), ("on", on)]:
                t.update(
                    {label + "_" + k: options[a][k] for k in ["wins", "high", "reward"]}
                )
        for j, key in enumerate(["gate_off", "gate"]):
            expected = report["results"][hero]["doses"][j]
            if not np.allclose(
                [totals[key][k] for k in ["wins", "high", "reward"]], expected[:3]
            ):
                raise ValueError("different population")
        result[hero] = {"roots": count, "arms": totals, "switches": switches}
    write(PUBLIC, result)
    print("reconciled", len(batch))


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    credit(assemble())
