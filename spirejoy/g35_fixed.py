"""Same-state draft readout at multiple graph strengths. Never used for fitting."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode, identity
from g26_model import Scratch, batch
from g27_graph import COEFS
from g33_fixed import interval, prob
from g34_menus import read_row
from g35_design import ARMS, OUT, PRE, STEPS
from g35_menus import FIXED, ROOT, lock

LEVELS = (0, 1, 2, 4)
COLUMNS = ("old", "full", "joy", "act1", "act2", "won", "floor")


def summarize(rows):
    result = {}
    for factor in LEVELS:
        chosen = np.asarray([r[factor]["value"] for r in rows])
        base = np.asarray([r[0]["value"] for r in rows])
        overlap = [r[factor]["top"] != r[0]["top"] for r in rows]
        movement = [0.5 * abs(r[factor]["p"] - r[0]["p"]).sum() for r in rows]
        result[str(factor)] = {
            "swaps": sum(overlap),
            "extreme": sum(int(r[factor]["p"].max() >= 0.995) for r in rows),
            "tv": interval(movement),
            "mean": dict(zip(COLUMNS, chosen.mean(0).tolist(), strict=True)),
            "gain": {
                k: interval(x) for k, x in zip(COLUMNS, (chosen - base).T, strict=True)
            },
            "skip": float(np.mean([r[factor]["skip"] for r in rows])),
        }
    return result


@torch.no_grad()
def readout(net, menus, is_parent):
    records = []
    for offset in range(0, len(menus), 32):
        ms = menus[offset : offset + 32]
        rows = [read_row(m, root=ROOT) for m in ms]
        b, e, z, mask = batch(rows)
        raw = net(b, torch.zeros_like(e)).masked_fill(~mask, -1e7)
        graph = e @ net.edges
        if is_parent and float((raw + graph - z).abs().max()) > 5e-4:
            raise ValueError("graph readback mismatch")
        for i, m in enumerate(ms):
            n = m["n"]
            outcomes = np.asarray(m["values"])
            if outcomes.shape != (5, n, 7) or not np.isfinite(outcomes).all():
                raise ValueError("missing action or continuation")
            if np.min(outcomes[:, :, 1] - outcomes[:, :, 0]) < -1e-8:
                raise ValueError("missing late credit")
            # Stream zero covers the original path and is not used to price a decision.
            later = outcomes[1:].mean(0)
            skip = np.array([a == 18 for a, _ in m["opts"]])
            record = {}
            for l in LEVELS:
                logits = (raw[i, :n] + l * graph[i, :n]).double().numpy()
                p = prob(logits)
                record[l] = {
                    "p": p,
                    "top": int(p.argmax()),
                    "skip": float(p[skip].sum()),
                    "value": p @ later,
                }
            records.append(record)
    return records


def run(step):
    if step not in (32, STEPS):
        raise ValueError(step)
    torch.set_num_threads(1)
    panel = json.loads((OUT / "panel.json").read_text())
    digest = lock()
    if any(panel[k] != v for k, v in digest.items()):
        raise ValueError("unmatched fixed menus")
    data = {"step": step, "inputs": digest, "models": {}}
    for h in HEROES:
        ms = panel[h]
        starts = [m["opening"] for m in ms]
        if (
            starts != sorted(set(starts))
            or not set(starts) <= set(FIXED)
            or any(m["hero"] != h or m["floor"] < 9 for m in ms)
        ):
            raise ValueError("invalid menu group")
        data[h] = {"menus": len(ms), "options": sum(m["n"] for m in ms), "actors": {}}
    for k in ("pre", *ARMS):
        folder = PRE if k == "pre" else OUT / k / f"step{step}"
        net = Scratch()
        net.load_state_dict(
            torch.load(folder / "scratch.pt", map_location="cpu", weights_only=True)
        )
        if not torch.equal(net.edges, torch.tensor(COEFS["strong"])):
            raise ValueError("unmatched graph")
        data["models"][k] = identity(folder)
        for h in HEROES:
            data[h]["actors"][k] = summarize(readout(net.eval(), panel[h], k == "pre"))
            print(
                h,
                k,
                [
                    (l, v["swaps"], round(v["gain"]["full"][0], 4))
                    for l, v in data[h]["actors"][k].items()
                ],
                flush=True,
            )
    Path(f"results/graph35-fixed{step}.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
