"""Use cached, held-out, all-action continuations with a single frozen follow-up policy."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g7_forks import select
from g7_probe import prepare, scores
from g8_collect import OUT as OLD
from g8_credit import panel
from g8_fit import apply
from g8_forks import DEST, RESULT, STARTS
from g8_probe import projection as original
from g8_run import policy as old_policy
from g9_collect import ROLES, TEST, TRAIN, read, write
from g9_probe import projection
from g9_run import KEYS, policy
from kg_report import GRAPH, Joy16RewardModel, Pulse, load_vocab, observe_run
from v9_data import decode

DESTINATION = Path("results/graph9-credit.json")


def cached(h, s, g, j):
    f = DEST / f"panel-{h}-{s}.bin"
    if not f.is_file():
        return panel(h, s, g, j)
    rows = list(decode(f))
    for r, p in zip(rows, g["picks"], strict=True):
        if r["a"] != p[3] or not np.array_equal(r["cls_kind"], np.array(p[2])[:, 0]):
            raise ValueError("changed intervention menu")
    return rows[j]


def collect():
    if set(STARTS).intersection(TRAIN + list(TEST)):
        raise ValueError("start overlap")
    batch = []
    for s in STARTS:
        for h in ROLES:
            (g,) = read(OLD / "gate" / f"{h}-{s}.gz")
            change = select(g)
            if change is None:
                continue
            j, (off, on) = change
            act, _, opts, _, _ = g["picks"][j]
            batch.append(
                (h, s, cached(h, s, g, j), (g["kg"][j][1], opts, act), off, on)
            )
    return batch


def predict(batch):
    meta = [(x, np.zeros_like(x["logits"])) for _, _, x, *_ in batch]
    menus = [m for _, _, _, m, *_ in batch]
    plain, scrambled = [prepare(meta, menus, r) for r in [False, True]]
    actions = {}
    for key in ("gate", "gate_off", *KEYS, "half", "misplaced"):
        if key in ("gate", "gate_off"):
            net, w, gate = original(key)
            scale = old_policy(key)["scale"]
        else:
            base = key if key in KEYS else "balanced"
            net, w, gate = projection(base)
            scale = policy(base)["scale"] * {"half": 0.5}.get(key, 1.0)
        z = scores(
            scrambled if key == "misplaced" else plain,
            net,
            w,
            scale,
            adapt=lambda b, w, s, gate=gate: apply(b, w, gate, s),
        )
        actions[key] = [int(np.argmax(v)) for v in z]
    return actions


def main():
    import torch

    torch.set_num_threads(2)
    batch = collect()
    actions = predict(batch)
    roles = json.loads(GRAPH.read_text())["roles"]
    vocab, judge = load_vocab(), Joy16RewardModel()
    report = json.loads(RESULT.read_text())
    out = {}
    for hero in ROLES:
        totals = {key: Counter() for key in actions}
        count = 0
        for i, (h, s, _, m, off, on) in enumerate(batch):
            if h != hero:
                continue
            if (actions["gate_off"][i], actions["gate"][i]) != (off, on):
                raise ValueError("selection drift")
            count += 1
            outcomes = []
            for a in range(len(m[1])):
                (g,) = read(DEST / f"{h}-{s}-{a}.gz")
                g.pop("kg")
                outcomes.append(
                    observe_run(g, h, "joy16", judge, Pulse(h), vocab, roles)
                )
            best = max(y["reward"] for y in outcomes)
            ref = actions["balanced_off"][i]
            for key, picks in actions.items():
                x = outcomes[picks[i]]
                delta = x["reward"] - outcomes[ref]["reward"]
                totals[key].update(
                    wins=x["wins"],
                    high=x["high"],
                    reward=x["reward"],
                    regret=best - x["reward"],
                    changed=int(picks[i] != ref),
                    better=int(delta > 1e-6),
                    worse=int(delta < -1e-6),
                )
        for j, key in enumerate(["gate_off", "gate"]):
            expected = report["results"][hero]["doses"][j]
            if not np.allclose(
                [totals[key][k] for k in ["wins", "high", "reward"]], expected[:3]
            ):
                raise ValueError("different reference population")
        out[hero] = {"roots": count, "arms": totals}
    write(DESTINATION, out)
    print("matched", len(batch))


if __name__ == "__main__":
    main()
