"""Fit a contextual graph multiplier with new continuation returns only."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g138_model as model
import g140_train as parent
import g141_train as towers
import g142_bank as data
import g142_gate as gate
import g142_play as play
from g26_eval import HEROES, encode
from g128_train import unpack
from v8_collect import digest

OUT = Path("results/graph142-training.json")
STEPS = 256
RIDGE = 0.0001
LR = 0.05


def origin():
    trained = json.loads(towers.OUT.read_text())
    if trained["inputs"] != towers.origin():
        raise ValueError("tower dependencies changed")
    files = [
        data.INDEX,
        towers.OUT,
        "g142_train.py",
        "g142_gate.py",
        "g142_bank.py",
        "g142_runner.py",
        "g142_play.py",
        "g138_model.py",
        "g69_policy.py",
        "g140_train.py",
        "g26_eval.py",
        "GRAPH142_PLAN.md",
    ]
    return {
        "actor": play.stamp("fixed"),
        "files": {str(p): digest(Path(p)) for p in files},
    }


def additional():
    d = json.loads(data.INDEX.read_text())
    if d["source"] != data.source():
        raise ValueError("unexpected menu source")
    more = {}
    for job, (sha, n) in zip(data.jobs(), d["hashes"], strict=True):
        p = data.path(job)
        if digest(p) != sha:
            raise ValueError("modified outcomes")
        r = data.bank.read(p)
        (_, h, s, act, _), j, _ = job
        if s in play.TEST or list(job[0]) != r["job"] or j != r["j"]:
            raise ValueError("contaminated sample")
        y = None if not n else parent.outcomes(r["values"])
        if y is not None and n != y["full"].size:
            raise ValueError("missing action comparison")
        more[(h, s, act, j)] = y
    return more


@torch.no_grad()
def raw(net, link, args):
    x, pad, pos, kind, e = args
    h = net.norm(net.build(model.inject(x, pos, e, link), (~pad)[:, None, None, :]))
    opt = h.gather(1, pos[..., None].expand(-1, -1, 32))
    return net.base.head_ooc(opt, h[:, 0], net.base.kind(kind))


def panel(part, more=None):
    if (part == "train") != (more is not None):
        raise ValueError("wrong outcomes")
    ref, _ = model.read(towers.START)
    net, link = model.read(play.folder(play.ARMS["fixed"]))
    rows, errors = parent.load(part, ref)
    docs = [t for t in rows if t["family"] == "draft"]
    counts = Counter()
    result = []
    for start in range(0, len(docs), 32):
        batch = docs[start : start + 32]
        args, _, _ = unpack([t["case"] for t in batch])
        logits = raw(net, link, args).numpy()
        base = raw(net, link * 0, args).numpy()
        for i, t in enumerate(batch):
            k = (t["hero"], t["opening"], t["tag"], t["index"])
            y = more.pop(k) if more is not None else t
            counts["all"] += 1
            if y is None:
                counts["excluded"] += 1
                continue
            if k[1] in play.TEST:
                raise ValueError("holdout leak")
            n = len(t["p"])
            cards = t["case"][2].eq(17).numpy()
            z, e = logits[i, :n], t["case"][3].numpy()
            if cards.sum() < 1 or y["full"].shape != (4, n):
                raise ValueError("wrong menu")
            counts["trials"] += 4 * n
            counts["wins"] += int(y["win"].sum())
            counts["informative"] += int(np.ptp((e @ gate.W)[cards]) > 1e-6)
            counts[k[0] + "/" + str(k[2])] += 1
            result.append(
                {
                    "key": k,
                    "z": z,
                    "plain": base[i, :n],
                    "edge": e,
                    "cards": cards,
                    "discount": y["full"].mean(0),
                    "original": t["full"].mean(0),
                    "clear": y["clear"].mean(0),
                    "quality": y["quality"].mean(0),
                    "passed": y["passed"].mean(0),
                }
            )
    if more:
        raise ValueError("unused extensions")
    return result, dict(counts), errors


def tensors(rows):
    def pad(get, value=0.0):
        return pad_sequence(
            [torch.tensor(get(t), dtype=torch.float64) for t in rows],
            batch_first=True,
            padding_value=value,
        )

    z = pad(lambda t: t["z"][t["cards"]], -1.0e6)
    x = pad(lambda t: gate.features(t["z"], t["edge"], t["cards"])[t["cards"]])
    strength = pad(lambda t: (t["edge"] @ gate.W)[t["cards"]])
    score = pad(lambda t: t["discount"][t["cards"]])
    counts = Counter(t["key"][0] for t in rows)
    if set(counts) != set(HEROES):
        raise ValueError("character imbalance")
    mass = torch.tensor([0.5 / counts[t["key"][0]] for t in rows], dtype=torch.float64)
    return z, x, strength, score, mass


def calibrate(batch, adaptive, steps=STEPS):
    z, x, strength, score, mass = batch
    weights = torch.nn.Parameter(torch.zeros(len(gate.FIELDS), dtype=z.dtype))
    inputs = x.clone()
    if not adaptive:
        inputs[..., :-1] = 0
    optimizer = torch.optim.Adam([weights], lr=LR)
    history = []
    for i in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        scale = 2 * torch.sigmoid(inputs @ weights)
        p = ((z + scale * strength) / 0.35).softmax(1)
        value = (p * score).sum(1) @ mass
        loss = -value + RIDGE * weights[:-1].square().sum()
        if i % 32 == 0 or i == steps:
            history.append(
                {
                    "step": i,
                    "objective": float(loss.detach()),
                    "conditional": float(value.detach()),
                }
            )
        if i < steps:
            loss.backward()
            optimizer.step()
    return weights.detach().float().tolist(), history


def main(mode):
    if mode not in ("fit", "reproduce"):
        raise ValueError(mode)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = origin()
    rows, counts, errors = panel("train", additional())
    if counts["all"] != 1061 or len(rows) < 1000:
        raise ValueError("wrong panel size")
    batch = tensors(rows)
    cfg = {}
    for key in ("constant", "joint"):
        w, history = calibrate(batch, key == "joint")
        cfg[key] = {"parameters": w, "history": history}
        print(key, w, history[-1])
    for k in ("bare", "input", "constant", "joint"):
        if mode == "reproduce" and not play.material(k).exists():
            raise ValueError("missing calibration")
        gate.export(
            play.material("fixed"),
            play.material(k),
            cfg.get(k, {}).get("parameters"),
            bare=k == "bare",
        )
    if origin() != src:
        raise ValueError("changed training inputs")
    out = {
        "inputs": src,
        "coverage": counts,
        "errors": errors,
        "fields": list(gate.FIELDS),
        "steps": STEPS,
        "lr": LR,
        "penalty": RIDGE,
        "models": cfg,
        "actors": {k: play.stamp(k) for k in play.NEW},
    }
    if mode == "reproduce" or OUT.exists():
        if json.loads(OUT.read_text()) != out:
            raise ValueError("fit drift")
        print("verified both calibrations")
    else:
        OUT.write_text(encode(out) + "\n")
    print(counts)


if __name__ == "__main__":
    main(sys.argv[1])
