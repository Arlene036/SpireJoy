"""Post-evaluation only. Replay every missed slow-starter offer and its alternatives."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g54_choices import events_after
from g55_bank import offset, pay
from g55_eval import execute, file, read, settings
from g55_windows import BIN
from v8_collect import digest
from v9_data import decode

CARD = "MASTER_PLANNER"
REPS = 4


def settle(g, start):
    suffix = [g["bosses"][str(i)] for i in range(start, len(g["bosses"]))]
    plays = [events_after(b, CARD) for b in suffix]
    active = [x for x in plays if x is not None]
    drawn = [
        b
        for b in suffix
        if any(
            e[0] == "draw" and e[2].removesuffix("_CARD") == CARD
            for _, (_, _, _, e) in b["events"]
        )
    ]
    w, j, *stats = pay(g, start)
    return {
        "won": w,
        "joy": j,
        "boss": stats[3],
        "clear3": stats[2],
        "later": bool(suffix),
        "drawn": bool(drawn),
        "discard_in_draw_fight": any(
            e[0] == "discard" for b in drawn for _, (_, _, _, e) in b["events"]
        ),
        "discard": any(
            e[0] == "discard" for b in suffix for _, (_, _, _, e) in b["events"]
        ),
        "played": bool(active),
        "discard_after": any(x["discard_events"] for x in active),
        "marked": any(x["proven_mark"] for x in active),
    }


def opportunities(g, windows, card_id, planning=True):
    probes = {v[0]: v for v in g["probes51"]}
    obs = {
        "legal": 0,
        "policy_top": 0,
        "trial_top": 0,
        "trial_below": 0,
        "selected": 0,
        "policy_mass": 0.0,
    }
    for j, ids, kinds, logits, chosen in windows:
        hit = (np.array(ids) == card_id) & np.isin(kinds, [1, 2])
        if not hit.any():
            continue
        obs["legal"] += 1
        obs["selected"] += int(hit[chosen])
        z = np.asarray(logits)
        prob = np.exp(z - z.max())
        obs["policy_top"] += int(hit[z.argmax()])
        obs["policy_mass"] += float(prob[hit].sum() / prob.sum())
        if len(z) > 1 and planning:
            probe = probes[j]
            q = np.asarray(probe[5]).sum(0)
            if probe[7] != chosen or len(q) != len(z):
                raise ValueError("inconsistent planner")
            obs["trial_top"] += int(q[hit].max() == q.max())
            obs["trial_below"] += int(q[hit].max() < q.max())
    obs["could"] = bool(obs["legal"])
    return obs


def run(task):
    r, menu, focus = task
    act, floor, options, picked, index = menu
    n = len(options)
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "fork"
        cmd, env = settings("full", "Silent", r["opening"], False)
        cmd[5:7] = ["sweep", p, str(index)]
        env.update(SPIRE_FORK53="10", SPIRE_REPS53=str(REPS), SPIRE_TRAIL54="1")
        g, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
        if any(g[t] != r[t] for t in ("picks", "floor", "won")) or any(
            g[t] != arms[picked][t] for t in ("deck", "bosses", "won", "floor")
        ):
            raise ValueError("mismatched replay")
        if [x["fork"] for x in arms] != [
            [index, act, u, i, n] for u in range(REPS) for i in range(n)
        ]:
            raise ValueError("unpaired alternatives")
        if any(x["practice"] or x["retry"] or "cap" in x for x in [g, *arms]):
            raise ValueError("incomplete menu")
        cmd[0] = BIN
        first = offset(g, index, False)
        by_mode = {}
        for mode in ("one", "off", "two"):
            env["SPIRE_SUFFIX55"] = mode
            main, *replay = map(json.loads, execute(cmd, env).stdout.splitlines())
            main.pop("windows55")
            windows = [x.pop("windows55") for x in replay]
            if main != g or (mode == "one" and replay != arms):
                raise ValueError("logging affected trajectory")
            if [x["fork"] for x in replay] != [x["fork"] for x in arms] or any(
                x["practice"]
                or x["retry"]
                or "cap" in x
                or (mode == "off" and x["probes51"])
                for x in replay
            ):
                raise ValueError("incomplete intervention")
            if any(
                x["bosses"][str(i)] != g["bosses"][str(i)]
                for x in replay
                for i in range(first)
            ):
                raise ValueError("prefix mismatch")
            metrics = [settle(x, first) for x in replay]
            for x, ws, m in zip(replay, windows, metrics, strict=True):
                m.update(opportunities(x, ws, options[focus][1], mode != "off"))
            by_mode[mode] = [
                {k: float(np.mean([x[k] for x in metrics[i::n]])) for k in metrics[0]}
                for i in range(n)
            ]
        d = next(x for x in decode(p) if x["index"] == index)
        if d["a"] != picked or d["dtype"] != 10 or len(d["logits"]) != n:
            raise ValueError("invalid offer")
        z = d["logits"].astype(float)
        probabilities = np.exp(z - z.max())
        probabilities /= probabilities.sum()
        return {
            "act": act,
            "floor": floor,
            "offered": focus,
            "chosen": picked,
            "prob": float(probabilities[focus]),
            "rank": int((probabilities > probabilities[focus]).sum() + 1),
            "suffix": by_mode,
        }


def main(workers):
    ids = {
        i
        for i, (k, name) in load_vocab().items()
        if k == "card" and name.removesuffix("_CARD") == CARD
    }
    tasks = []
    for row in read("full")["Silent"]:
        for menu in row["picks"]:
            indices = [
                i for i, (kind, v) in enumerate(menu[2]) if kind == 17 and v in ids
            ]
            if not indices or menu[3] in indices:
                continue
            if len(indices) != 1:
                raise ValueError("ambiguous offer")
            tasks.append((row, menu, indices[0]))
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(run, tasks))
    out = {
        "source": digest(file("full")),
        "reps": REPS,
        "observer": digest(BIN),
        "name": CARD,
        "rows": data,
        "starts": len({x["opening"] for x, _, _ in tasks}),
    }
    Path("results/graph55-offers.json").write_text(encode(out) + "\n")
    print(len(data), out["starts"])


if __name__ == "__main__":
    main(int(sys.argv[1]))
