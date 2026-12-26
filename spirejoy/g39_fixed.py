"""Same-state draft readout at multiple graph strengths. Never used for fitting."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode, identity
from g26_model import batch
from g27_graph import COEFS
from g33_fixed import interval, prob
from g34_menus import read_row
from g37_fixed import LEVELS, summarize
from g38_measure import sensitivity
from g39_design import ARMS, OUT, PRE, STEPS
from g39_menus import FIXED, ROOT, lock
from g39_model import Context


@torch.no_grad()
def readout(net, menus, is_parent):
    records = []
    for offset in range(0, len(menus), 32):
        ms = menus[offset : offset + 32]
        rows = [read_row(m, root=ROOT) for m in ms]
        b, e, z, mask = batch(rows)
        raw = net(b, torch.zeros_like(e)).masked_fill(~mask, -1e7)
        graph = e @ net.edges
        applied = net(b, e).masked_fill(~mask, -1e7)
        context = applied - raw - graph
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
            later = outcomes[1:].mean(0)[:, 1:]
            later[:, 0] = 0.5 * (later[:, 1] + later[:, 4])
            skip = np.array([a == 18 for a, _ in m["opts"]])
            record = {}
            for l in (*LEVELS, "direct", "learned", "gain4"):
                if l == "direct":
                    residual = graph[i, :n]
                elif l == "learned":
                    residual = context[i, :n]
                elif l == "gain4":
                    residual = 4 * graph[i, :n] + context[i, :n]
                else:
                    residual = l * (graph[i, :n] + context[i, :n])
                logits = (raw[i, :n] + residual).double().numpy()
                p = prob(logits)
                record[l] = {
                    "raw": raw[i, :n].double().numpy(),
                    "edge": residual.double().numpy(),
                    "active": bool(e[i, :n].abs().sum()),
                    "p": p,
                    "top": int(p.argmax()),
                    "skip": float(p[skip].sum()),
                    "value": p @ later,
                }
            records.append(record)
    return records


def compare(cur, l, base):
    diffs = [(a[l], a[base]) for a in cur]
    tv = [abs(x["p"] - y["p"]).sum() / 2 for x, y in diffs]
    return {
        "with_edges": sum(x["active"] for x, y in diffs),
        "tv": interval(tv),
        "changed": sum(int(v > 1e-6) for v in tv),
        "swaps": sum(x["top"] != y["top"] for x, y in diffs),
        "joy": interval([x["value"][1] - y["value"][1] for x, y in diffs]),
        "act1": interval([x["value"][2] - y["value"][2] for x, y in diffs]),
    }


def run(step):
    if step not in (64, STEPS):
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
            or any(m["hero"] != h or m["floor"] < 4 for m in ms)
        ):
            raise ValueError("invalid menu group")
        data[h] = {"menus": len(ms), "options": sum(m["n"] for m in ms), "actors": {}}
    records = {h: {} for h in HEROES}
    for k in ("pre", *ARMS):
        folder = PRE if k == "pre" else OUT / k / f"step{step}"
        net = Context(k == "tokens")
        w = torch.load(folder / "scratch.pt", map_location="cpu", weights_only=True)
        if k == "pre":
            w["link"] = torch.zeros_like(net.link)
        net.load_state_dict(w)
        if not torch.equal(net.edges, torch.tensor(COEFS["strong"])):
            raise ValueError("unmatched graph")
        data["models"][k] = identity(folder)
        for h in HEROES:
            cur = records[h][k] = readout(net.eval(), panel[h], k == "pre")
            stats = data[h]["actors"][k] = summarize(cur)
            stats["1"]["ablation"] = {
                str(l) + "-" + str(base): compare(cur, l, base)
                for l, base in (
                    ("direct", 0),
                    ("learned", 0),
                    (1, "direct"),
                    (1, "learned"),
                    (1, 0),
                    ("gain4", 1),
                )
            }
            stats["1"]["sensitivity"] = sensitivity(panel[h], cur)
            for ref in ("pre", "course", "guard", "boss"):
                if ref not in records[h] or ref == k:
                    continue
                diffs = [
                    (a[1], b[1]) for a, b in zip(cur, records[h][ref], strict=True)
                ]
                stats["1"]["vs_" + ref] = {
                    "swaps": sum(a["top"] != b["top"] for a, b in diffs),
                    "tv": interval([abs(a["p"] - b["p"]).sum() / 2 for a, b in diffs]),
                    "delta_q": interval(
                        [a["value"][0] - b["value"][0] for a, b in diffs]
                    ),
                }
            print(
                h,
                k,
                [
                    (l, v["swaps"], round(v["gain"]["joint"][0], 4))
                    for l, v in data[h]["actors"][k].items()
                ],
                flush=True,
            )
    Path(f"results/graph39-fixed{step}.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
