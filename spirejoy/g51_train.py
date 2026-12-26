"""Self-play, independent student versus bounded correction, equal update budget."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g26_train import checkpoint
from g44_train import Buffer
from g49_bank import BASE as OLD
from g49_train import cycle, delta, groups, losses, read, target
from g50_data import OUT
from g50_train import additions, init, stats
from g51_bank import CFG, ROOT, path, stamp, tasks, validate
from v8_collect import digest
from v9_data import decode

MODES = ("free", "limited")
STEPS = 136
EPOCHS = 8
SIZES = (24, 6, 8)
FILES = (
    "g51_train.py",
    "g51_bank.py",
    "g50_train.py",
    "g49_train.py",
    "g48_train.py",
    "g39_model.py",
    "g26_model.py",
    "v8_model.py",
)


def distribution(q, z, a):
    v = q.mean(0) + CFG[6] * np.clip(z - z.max(), -8, 0)
    mass = np.exp((v - v.max()) / 18.0)
    y = 0.65 * mass / mass.sum()
    y[a] += 0.35
    return y.astype(np.float32)


def examples(k, limit=True):
    root = ROOT / k
    if json.loads((root / "origin.json").read_text()) != stamp() or json.loads(
        (root / "complete.json").read_text()
    ) != {path(t).name: digest(path(t)) for t in tasks(k)}:
        raise ValueError("changed bank")
    rng = np.random.default_rng(5151)
    for t in tasks(k):
        p = path(t)
        d = json.loads(p.read_text())
        if d["digest"] != digest(p.with_suffix(".z")):
            raise ValueError("changed teacher")
        probes = d["probes"]
        if limit:
            rng.shuffle(probes)
            probes = [x for x in probes if x[3] == 1][:36] + [
                x for x in probes if x[3] != 1
            ][:10]
        by_idx = {x[0]: x for x in probes}
        for r in decode(Buffer(p.with_suffix(".z"))):
            x = by_idx.pop(r["index"], None)
            if x is None:
                continue
            q = validate(r, x)
            r = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in r.items()}
            r.update(
                hero=t[1],
                case=t[2],
                act=x[4],
                pay=q.mean(0),
                sample=x[-2],
                label=distribution(q, r["logits"], x[-1]),
            )
            yield r
        if by_idx:
            raise ValueError("missing combat")


def fight_score(raw, parent, mode):
    if mode == "free":
        return raw
    if mode == "limited":
        return parent + 2 * torch.tanh(raw / 2)
    raise ValueError(mode)


def fit(mode, streams, source):
    net = init()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.005)
    rng = np.random.default_rng(51032)
    history = []
    for epoch in range(EPOCHS):
        schedule = [cycle(g, STEPS * SIZES[i // 2], rng) for i, g in enumerate(streams)]
        sums = [0.0, 0.0]
        for j in range(STEPS):
            opt.zero_grad(set_to_none=True)
            for tower, idx in enumerate((range(4), range(4, 6))):
                rows = []
                for i in idx:
                    n = SIZES[i // 2]
                    rows.extend(schedule[i][j * n : (j + 1) * n])
                b, e, z, m = batch(rows)
                y = torch.nn.utils.rnn.pad_sequence(
                    [r["y"] for r in rows], batch_first=True
                )
                if tower == 0:
                    pred = fight_score(net(b, e), z, mode)
                    loss = torch.nn.functional.cross_entropy(
                        pred.masked_fill(~m, -1.0e7), y
                    )
                else:
                    loss = losses(delta(net, b, e), m, y)
                sums[tower] += loss.item()
                (loss * 0.5).backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        history.append([v / STEPS for v in sums])
        print(mode, epoch + 1, history[-1], flush=True)
    p = ROOT / mode
    record = {
        "name": mode,
        "source": source,
        "history": history,
        "weights": checkpoint(net, p),
        "tensor": digest(p / "scratch.pt"),
        "files": {f: digest(Path(f)) for f in FILES},
        "groups": list(map(len, streams)),
        "sizes": SIZES,
        "steps": STEPS,
        "graph_norm": net.link.detach().norm().item(),
        "parameters": sum(x.numel() for x in net.parameters()),
    }
    (p / "training.json").write_text(encode(record))


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    stock, info = read("train")
    late = additions()
    draft = groups(stock + late)[2:]
    turns = list(examples("train"))
    for r in turns:
        r["y"] = torch.from_numpy(r["label"])
    for group in draft:
        for r in group:
            r["y"] = torch.tensor(target(r, "assisted"), dtype=torch.float32)
    streams = [
        [r for r in turns if r["hero"] == h and (r["dtype"] == 1) == main]
        for main in (True, False)
        for h in HEROES
    ] + draft
    source = {
        "initial": digest(OLD / "joy/scratch.pt"),
        "stock": info,
        "late": stats(late),
        "manifest": digest(OUT / "complete.json"),
        "bank": digest(ROOT / "train/complete.json"),
    }
    print("training", list(map(len, streams)), flush=True)
    for k in sys.argv[1:] or MODES:
        if k not in MODES:
            raise ValueError(k)
        fit(k, streams, source)


if __name__ == "__main__":
    main()
