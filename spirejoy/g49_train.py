"""Joint draft and turn correction from matched outcome differences."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from g26_eval import encode
from g26_model import batch
from g26_train import checkpoint
from g39_model import Context
from g44_train import Buffer
from g48_train import utility
from g49_bank import BASE
from g49_data import jobs, lock, path
from v8_collect import digest
from v9_data import decode

FILES = (
    "g49_train.py",
    "g49_data.py",
    "g26_model.py",
    "g39_model.py",
    "g48_train.py",
    "v8_model.py",
)
SCALE = 0.04
EPOCHS = 6
SIZE = 48


def read(split):
    folder = BASE / split
    manifest = folder / "complete.json"
    todo = jobs(split)
    if json.loads((folder / "source.json").read_text()) != lock(split) or json.loads(
        manifest.read_text()
    ) != {str(path(j)): digest(path(j)) for j in todo}:
        raise ValueError("changed data")
    rows = []
    counts = Counter()
    for job in todo:
        dst = path(job)
        meta = json.loads(dst.read_text())
        p = dst.with_suffix(".z")
        s, h = job[1][:2]
        if digest(p) != meta["digest"] or (s, h) != (meta["opening"], meta["hero"]):
            raise ValueError("wrong source")
        for r in decode(Buffer(p)):
            entry = meta["menus"].pop(str(r["index"]))
            if (
                r["a"] != entry["actual"]
                or r["dtype"] != entry["kind"]
                or r["dtype"] not in (1, 10)
            ):
                raise ValueError("misaligned action")
            if entry["edge"] is None:
                del entry["edge"]
            r.update(entry, case=s, hero=h)
            utility(r, "long")
            rows.append(r)
            tag = "draft" if r["dtype"] == 10 else "turn"
            counts.update(
                menus=1,
                options=r["n_classes"],
                winning_paths=int(np.asarray(r["returns"])[:, :, 0].sum()),
            )
            counts[f"{h}_act{r['act']}_{tag}"] += 1
        if meta["menus"]:
            raise ValueError("missing tokens")
    return rows, {"counts": dict(counts), "manifest": digest(manifest)}


def reward(r, phase):
    v = np.asarray(r["returns"], float)
    if phase == "joy":
        return 0.5 * v[:, :, 1]
    if phase == "strict":
        return 0.5 * (v[:, :, 0] + v[:, :, 1])
    if phase == "assisted":
        q = utility(r, "long")
        if r["dtype"] == 1:
            q = (
                q
                + 0.20 * v[:, :, 4]
                + 0.10 * v[:, :, 5]
                + 0.12 * v[:, :, 6] / (100 + v[:, :, 6])
            )
        return q
    raise ValueError("unknown phase")


def target(r, phase):
    q = reward(r, phase)
    # Retain the sign only when the two continuations agree on the pair.
    gap = q[:, :, None] - q[:, None, :]
    agreed = (gap > 1e-9).all(0) | (gap < -1e-9).all(0)
    return (np.clip(gap.mean(0) / SCALE, -2.0, 2.0) * agreed).mean(1)


def delta(net, b, e):
    z = net(b, e)
    return 2 * torch.tanh(z * 0.5)


def losses(z, mask, y):
    count = mask.sum(1)
    err = (z - y).masked_fill(~mask, 0.0)
    m = err.sum(1) / count
    return ((err - m[:, None]).masked_fill(~mask, 0.0).square().sum(1) / count).mean()


def groups(rows):
    # Alternate towers within each step. Same character balance in every arm.
    return [
        [r for r in rows if r["dtype"] == k and r["hero"] == h]
        for k in (1, 10)
        for h in ("Ironclad", "Silent")
    ]


def cycle(items, n, rng):
    if not items:
        raise ValueError("missing character")
    return [
        items[j]
        for _ in range(1 + n // len(items))
        for j in rng.permutation(len(items))
    ][:n]


def save(net, name, info, history):
    p = BASE / name
    hashes = checkpoint(net, p)
    record = {
        "name": name,
        "history": history,
        "source": info,
        "parameters": sum(p.numel() for p in net.parameters()),
        "files": {k: digest(Path(k)) for k in FILES},
        "weights": hashes,
        "tensor": digest(p / "scratch.pt"),
        "graph_norm": net.link.detach().norm().item(),
    }
    (p / "training.json").write_text(encode(record))
    print(name, history[-1], record["graph_norm"], flush=True)


def fit(rows, info, key):
    early = key == "early"
    subsets = groups([r for r in rows if not early or r["act"] == 1])
    steps = (max(map(len, groups(rows))) + SIZE // 2 - 1) // (SIZE // 2)
    net = Context(True)
    for head in [net.base.head_combat, net.base.head_ooc]:
        torch.nn.init.zeros_(head.out.weight)
        torch.nn.init.zeros_(head.out.bias)
    rng = np.random.default_rng(49140)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.005)
    history = []
    for phase in ("joy", "strict" if key == "strict" else "assisted"):
        targets = {
            id(r): torch.tensor(target(r, phase), dtype=torch.float32) for r in rows
        }
        for epoch in range(EPOCHS):
            total = [0.0, 0.0]
            schedule = [cycle(items, steps * SIZE // 2, rng) for items in subsets]
            for step in range(steps):
                opt.zero_grad(set_to_none=True)
                for tower in (0, 1):
                    part = [
                        r
                        for g in schedule[2 * tower : 2 * tower + 2]
                        for r in g[step * SIZE // 2 : (step + 1) * SIZE // 2]
                    ]
                    b, e, _, m = batch(part)
                    pred = delta(net, b, e)
                    y = torch.nn.utils.rnn.pad_sequence(
                        [targets[id(r)] for r in part], batch_first=True
                    )
                    loss = losses(pred, m, y)
                    total[tower] += loss.item()
                    (loss / 2).backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            history.append(
                {
                    "phase": phase,
                    "epoch": epoch + 1,
                    "turn": total[0] / steps,
                    "draft": total[1] / steps,
                }
            )
        if phase == "joy" and key == "joint":
            save(net, "joy", info, history)
        elif phase == "joy" and key == "strict":
            state = torch.load(BASE / "joy/scratch.pt", weights_only=True)
            if not all(torch.equal(x, state[k]) for k, x in net.state_dict().items()):
                raise ValueError("pretraining mismatch")
    save(
        net,
        key,
        {**info, "per_group": list(map(len, subsets)), "steps_per_epoch": steps},
        history,
    )


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows, info = read("train")
    print(info, flush=True)
    for name in sys.argv[1:]:
        if name not in ("joint", "strict", "early"):
            raise ValueError(name)
        fit(rows, info, name)


if __name__ == "__main__":
    main()
