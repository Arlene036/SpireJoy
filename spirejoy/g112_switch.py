"""Test changed combat rankings with all legal outcomes, independently of search agreement."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import g112_entries as entries
import g112_transfer as transfer
from g26_eval import HEROES, encode
from g26_model import batch
from g53_screen import execute
from g65_panel import paired
from g76_train import read_net
from g112_play import ARMS, folder, settings, stamp
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_data import decode

RESULT = Path("results/graph112-switch.json")
FOLLOW = ("control_net", "full_net")
REPS = 2


def changed(before, after, target):
    if before == after:
        return None
    if before == target:
        return "depart"
    if after == target:
        return "adopt"
    return "other"


def select(rows, g, first, nets):
    # Condition on a changed top action. No downstream outcomes select a hand.
    fights = {j: idx for j, idx, *_ in g["probes51"]}
    found = {}
    for start in range(0, len(rows), 32):
        group = rows[start : start + 32]
        b, e, _, mask = batch(group)
        scores = {
            k: net(b, e).masked_fill(~mask, -1e7).argmax(1).tolist()
            for k, net in nets.items()
        }
        for i, r in enumerate(group):
            j = r["index"]
            if fights[j] - first not in (1, 2):
                continue
            base = scores["control"][i]
            trial = scores["full"][i]
            label = changed(base, trial, int(r["logits"].argmax()))
            if label and label not in found:
                found[label] = (r, g["trace54"][:j], fights[j], base, trial)
    return found


def branch(inputs):
    hero, s, tag, case, k = inputs
    r, cut, idx, base, trial = case
    c, e = settings(k, hero, s, False)
    e.update(
        SPIRE_PREFIX62=encode(cut),
        SPIRE_TRAIL54="1",
        SPIRE_STREAM="112045373",
        SPIRE_FORK53=str(r["dtype"]),
        SPIRE_REPS53=str(REPS),
    )
    j = len(cut)
    n = r["n_classes"]
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "s.bin"
        c[5:7] = ["sweep", p, str(j)]
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        m = next(decode(p))
        if (
            m["index"] != j
            or g["trace54"][:j] != cut
            or g["restart62"] != j
            or any(
                not np.array_equal(r[key], m[key])
                for key in ("cat", "cont", "cls_kind", "cls_tok")
            )
            or [a["fork"] for a in arms]
            != [[j, 2, u, i, n] for u in range(REPS) for i in range(n)]
            or g["bosses"] != arms[m["a"]]["bosses"]
        ):
            raise ValueError("changed menu or unmatched branches")
    results = []
    for a in arms:
        if a["practice"] or a["retry"] or ("cap" in a and a["cap"][0] != "turns"):
            raise ValueError("bad rollout")
        b = a["bosses"][str(idx)]
        if b["act"] != 2:
            raise ValueError("changed encounter")
        value = scalar(credit(b, limit=window(b, True))[0])
        results.append([int(b["cleared"]), value, int(b["cleared"]) * value])
    z = np.asarray(results).reshape(REPS, n, 3).mean(0)
    return tag, s, k, n, z[base], z[trial], z.mean(0)


def summarize(records):
    out = {}
    for tag in sorted({x[0] for x in records}):
        group = [x for x in records if x[0] == tag]
        ids = sorted({x[1] for x in group})
        for s in ids:
            if Counter(x[2] for x in group if x[1] == s) != Counter(FOLLOW):
                raise ValueError("different follow-up policies")

        def compare(subset, ids=ids):
            base, trial, all_actions = [
                np.stack([x[i] for x in subset]) for i in (4, 5, 6)
            ]
            delta = np.stack(
                [(trial - base)[[x[1] == s for x in subset]].mean(0) for s in ids]
            )
            return {
                field: {
                    "base": float(base[:, i].mean()),
                    "trial": float(trial[:, i].mean()),
                    "uniform": float(all_actions[:, i].mean()),
                    "delta": paired(delta[:, i]),
                }
                for i, field in enumerate(("clear", "joy", "cleared_joy"))
            }

        out[tag] = {
            "menus": len(ids),
            "branches": sum(x[3] * REPS for x in group),
            "both": compare(group),
            **{k: compare([x for x in group if x[2] == k]) for k in FOLLOW},
        }
    return out


def main(n):
    torch.set_num_threads(1)
    nets = {k: read_net(folder(ARMS[k])) for k in ("control", "full")}
    traces = {}

    def record(c, e):
        x = transfer.run(c, e)
        traces[int(c[4])] = json.loads(x.stdout)
        return x

    ans = {
        "source": digest(Path(__file__)),
        "reference": digest(transfer.RESULT),
        "reps": REPS,
        "actors": {k: stamp(k) for k in (*FOLLOW, transfer.REF)},
    }
    with (
        torch.no_grad(),
        patch.object(entries, "execute", record),
        ThreadPoolExecutor(n) as pool,
    ):
        for h in HEROES:
            jobs = transfer.jobs(h)
            tasks = []
            count = 0
            for (r, _), rows in zip(
                jobs, pool.map(transfer.capture, jobs), strict=True
            ):
                s = r["opening"]
                count += len(rows)
                g = traces.pop(s)
                for tag, case in select(rows, g, r["first"], nets).items():
                    tasks.extend((h, s, tag, case, k) for k in FOLLOW)
            if count != json.loads(transfer.RESULT.read_text())[h]["top"]["menus"]:
                raise ValueError("different panel")
            print(h, len(tasks), flush=True)
            ans[h] = summarize(list(pool.map(branch, tasks)))
            print(
                h,
                {k: v["both"]["clear"]["delta"] for k, v in ans[h].items()},
                flush=True,
            )
    RESULT.write_text(encode(ans) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
