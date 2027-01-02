"""Re-estimate both self-trained towers with repeated draft forks and cleared first windows."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import g141_train as towers
import g142_train as parent
import g143_play as play
from g26_eval import encode, identity
from v8_collect import digest

OUT = Path("results/graph143-training.json")


def origin():
    if json.loads(parent.OUT.read_text())["inputs"] != parent.origin():
        raise ValueError("changed calibration")
    return {
        str(p): digest(Path(p))
        for p in (
            parent.OUT,
            "g143_train.py",
            "g143_runner.py",
            "g143_play.py",
            "GRAPH143_PLAN.md",
            "g141_rank.py",
            "g141_train.py",
            "g142_train.py",
        )
    }


def corrected(t):
    q = t["full"] - 0.06 * (1 - t["clear"]) * t["quality"]
    if (
        not np.isfinite(q).all()
        or q.shape[0] != 4
        or q.min() < -1e-10
        or q.max() > 1.000001
    ):
        raise ValueError("invalid returns")
    return q.clip(0, 1)


def assign(t, more, counts):
    a = corrected(t)
    key = t["hero"] + "/" + t["family"]
    counts[key + "/corrected"] += int(np.count_nonzero(t["full"] - a))
    counts[key + "/trials"] += int(a.size)
    if t["family"] == "draft":
        extra = more.pop((t["hero"], t["opening"], t["tag"], t["index"]))
        b = corrected(extra)
        if a.shape != b.shape:
            raise ValueError("unmatched extra menu")
        counts[key + "/corrected"] += int(np.count_nonzero(extra["full"] - b))
        counts[key + "/trials"] += int(b.size)
        counts[key + "/extra_wins"] += int(extra["win"].sum())
        t["full"] = 0.5 * (a + b)
        groups = np.repeat(np.stack([a.mean(0), b.mean(0)]), 2, axis=0)
    else:
        t["full"] = groups = a
    ix = towers.pairs(groups)
    t["ordered"] = ix
    counts[key + "/pairs"] += len(ix)
    counts[key + "/eligible"] += int(bool(len(ix)))
    counts[key + "/total"] += 1


def main(mode):
    if mode not in ("fit", "reproduce"):
        raise ValueError(mode)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = origin()
    ref = towers.read_net(towers.START).requires_grad_(False)
    rows, err = towers.base.load("train", ref)
    extra = parent.additional()
    if len(rows) != 3044 or len(extra) != 1061:
        raise ValueError("coverage")
    support = Counter()
    for t in rows:
        if t["opening"] in play.TEST:
            raise ValueError("overlap")
        assign(t, extra, support)
    if extra:
        raise ValueError("unused extra outcomes")
    scale = towers.base.scales(rows)
    coverage = towers.base.label(rows, scale)
    nets, links, hist, exposure = towers.fit(ref, rows, False)
    if len(hist) != 16 or exposure != json.loads(towers.OUT.read_text())["exposure"]:
        raise ValueError("unmatched budget")
    net, w = nets["joint"], links["joint"]
    folder = play.folder(play.ARMS["joint"])
    if mode == "fit" and not folder.exists():
        towers.checkpoint(net, folder)
        towers.model.write(folder, w, {})
    towers.check(net, w, folder)
    weights = json.loads(parent.OUT.read_text())["models"]["joint"]["parameters"]
    for k in ("joint", "input", "bare"):
        dest = play.material(k)
        if mode == "reproduce" and not dest.exists():
            raise ValueError("missing export")
        parent.gate.export(
            folder / "edges.json",
            dest,
            weights if k == "joint" else None,
            bare=k == "bare",
        )
    if origin() != src:
        raise ValueError("changed dependencies")
    out = {
        "inputs": src,
        "intervention": coverage,
        "scale": scale,
        "errors": err,
        "steps": len(hist) * 16,
        "batch_per_tower": towers.base.BATCH,
        "history": hist,
        "exposure": exposure,
        "pair_support": support,
        "changed": towers.compare(ref, net),
        "input_norm": float(w.norm().detach()),
        "weights": identity(folder),
        "tensor": digest(folder / "scratch.pt"),
        "actors": {k: play.stamp(k) for k in play.NEW},
    }
    if mode == "reproduce" or OUT.exists():
        if json.loads(OUT.read_text()) != out:
            raise ValueError("mismatched fit")
        print("matched both towers, graph calibration and training record")
    else:
        OUT.write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
