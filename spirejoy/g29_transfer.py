"""Matched public inputs. Turn the graph off and measure retained preference and policy entropy."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from g26_eval import HEROES, STREAM, encode
from g26_model import Scratch, batch
from g28_rollout import collect
from g29_eval import POLICIES, PRE, SUBSET, lock


def sample(job):
    tmp, h, opening = job
    _, rows = collect(PRE, h, opening, STREAM, tmp / f"{h}-{opening}.bin")
    return [r for r in rows if r["sample"] or "edge" in r]


def group(r):
    return "combat" if r["is_combat"] else "draft" if "edge" in r else "build"


@torch.no_grad()
def inspect(rows, models):
    result = {key: Counter() for key in models}
    rows = sorted(rows, key=lambda row: row["n_tok"])
    for i in range(0, len(rows), 48):
        chunk = rows[i : i + 48]
        b, e, z, m = batch(chunk)
        parent = models["pre"]
        with_graph = parent(b, e).masked_fill(~m, -1e7)
        if (with_graph - z).abs().max() > 5e-4:
            raise ValueError("different actor output")
        raw = parent(b, torch.zeros_like(e)).masked_fill(~m, -1e7)
        orig = raw.argmax(1)
        target = with_graph.argmax(1)
        switch = orig != target
        for key, net in models.items():
            data = result[key]
            logits = net(b, e).masked_fill(~m, -1e7)
            direct = net(b, torch.zeros_like(e)).masked_fill(~m, -1e7)
            prob = logits.softmax(1)
            data["count"] += len(chunk)
            data["extreme"] += int((prob.max(1).values >= 0.995).sum())
            data["entropy"] += float((-prob * logits.log_softmax(1)).sum())
            data["conflicts"] += int(switch.sum())
            data["retained"] += int((switch & (direct.argmax(1) == target)).sum())
            data["reverted"] += int((switch & (direct.argmax(1) == orig)).sum())
            data["switches"] += int((logits.argmax(1) != direct.argmax(1)).sum())
            data["changed"] += int((logits.argmax(1) != target).sum())
            data["skip_mass"] += float((prob * (b.cls_kind == 18)).sum())
    return result


def main():
    torch.set_num_threads(1)
    models = {}
    for k, folder in POLICIES.items():
        net = Scratch()
        net.load_state_dict(
            torch.load(folder / "scratch.pt", map_location="cpu", weights_only=True)
        )
        models[k] = net.eval()
    result = {"locks": {k: lock(k) for k in POLICIES}}
    for h in HEROES:
        with TemporaryDirectory() as folder, ThreadPoolExecutor(3) as pool:
            groups = pool.map(sample, [(Path(folder), h, s) for s in SUBSET])
            rows = [row for group_rows in groups for row in group_rows]
        result[h] = {
            t: inspect([r for r in rows if group(r) == t], models)
            for t in ("draft", "build", "combat")
        }
        print(h, result[h]["draft"]["delayed"], flush=True)
    Path("results/graph29-transfer.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
