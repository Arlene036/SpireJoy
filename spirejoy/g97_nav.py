"""Learn map and camp choices from paired self-play, never from player actions."""

import json
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

from g26_eval import HEROES, encode, identity
from g26_model import batch
from g26_train import checkpoint
from g65_panel import paired
from g76_train import read_net
from g97_bank import BASE, FIELDS, REPS, bank, config
from g97_play import PARENT, TEST
from v8_collect import digest

ARMS = ("terminal", "bridge")
STEPS = 8
SIZE = 32
OUT = Path("results/graph97-navigation.json")


def signals(x, k):
    """Gaps rather than the winning indicator alone determine evidence strength."""
    if (
        x.ndim != 3
        or x.shape[0] != REPS
        or x.shape[1] < 2
        or x.shape[-1] != len(FIELDS)
        or not np.isfinite(x).all()
        or k not in ARMS
    ):
        raise ValueError("invalid labels")
    win, joy, clear = x.mean(0)[:, :3].T
    score = win + joy + (0.35 * clear if k == "bridge" else 0.0)
    d = score[:, None] - score[None, :]
    # Divide by the number of unordered action pairs, average over menus.
    return np.minimum(np.maximum(d, 0.0), 0.35) / (len(score) * (len(score) - 1) / 2)


def objective(logits, pairs):
    return (
        (F.softplus(logits[:, None, :] - logits[:, :, None]) * pairs).sum((1, 2)).mean()
    )


def train(k, rows):
    root = BASE / ("nav_" + k)
    net = read_net(PARENT / "step128").train()
    opt = torch.optim.AdamW(
        [x for x in net.parameters() if x.requires_grad], lr=0.0008, weight_decay=0.005
    )
    weights = [
        torch.tensor(signals(r["returns"], k), dtype=torch.float32) for r in rows
    ]
    history = []
    for epoch in range(STEPS):
        order = Random(970110 + epoch).sample(range(len(rows)), len(rows))
        loss_sum = 0.0
        for start in range(0, len(order), SIZE):
            subset = order[start : start + SIZE]
            b, e, _, mask = batch([rows[i] for i in subset])
            if (
                e.any()
                or b.is_combat.any()
                or not ((b.dtype == 9) | (b.dtype == 15)).all()
            ):
                raise ValueError("non-route training row")
            pairs = torch.zeros(*mask.shape, mask.shape[1])
            for j, i in enumerate(subset):
                n = len(weights[i])
                if int(mask[j].sum()) != n:
                    raise ValueError("partial alternatives")
                pairs[j, :n, :n] = weights[i]
            opt.zero_grad(set_to_none=True)
            loss = objective(net(b, e), pairs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 0.6, error_if_nonfinite=True
            )
            opt.step()
            loss_sum += len(subset) * float(loss.detach())
        history.append(loss_sum / len(order))
        print(k, epoch + 1, history[-1], flush=True)
    root.mkdir(exist_ok=False)
    info = {
        "weights": checkpoint(net, root),
        "tensor": digest(root / "scratch.pt"),
        "parent": digest(PARENT / "step128/scratch.pt"),
        "actor": k,
        "objective": history,
        "bank": digest(BASE / "menus.jsonl"),
        "code": digest(Path(__file__)),
    }
    (root / "training.json").write_text(encode(info))
    return info


@torch.no_grad()
def probabilities(net, rows, verify=False):
    out = []
    for j in range(0, len(rows), SIZE):
        b, e, z, m = batch(rows[j : j + SIZE])
        pred = net(b, e)
        if verify and (z[m] - pred[m]).abs().max() > 5e-4:
            raise ValueError("navigation logits do not match training sampler")
        p = pred.masked_fill(~m, -1e7).softmax(1)
        out.extend([x[y].double().numpy() for x, y in zip(p, m, strict=True)])
    return out


def describe(rows):
    changed = 0
    for r in rows:
        y = r["returns"].mean(0)
        q = y[:, 0] + y[:, 1]
        changed += int(q.argmax() != (q + 0.35 * y[:, 2]).argmax())
    return {
        "menus": len(rows),
        "arms": sum(r["n_classes"] for r in rows),
        "wins": int(sum(r["returns"][:, :, 0].sum() for r in rows)),
        "clear_diff": sum(int(np.ptp(r["returns"][:, :, 2].mean(0)) > 0) for r in rows),
        "new_top": changed,
        "later": sum(r["act"] > 1 for r in rows),
    }


def evaluate(rows):
    base = read_net(PARENT / "step128")
    p = {"practice": probabilities(base, rows, True)}
    for k in ARMS:
        p[k] = probabilities(read_net(BASE / ("nav_" + k)), rows)
    pay = [r["returns"].mean(0) for r in rows]
    out = {}
    for a, b in [
        ("terminal", "practice"),
        ("bridge", "practice"),
        ("bridge", "terminal"),
    ]:
        delta = np.stack([(x - y) @ q for x, y, q in zip(p[a], p[b], pay, strict=True)])
        out[a + "-" + b] = {t: paired(delta[:, i]) for i, t in enumerate(FIELDS)}
        out[a + "-" + b]["top"] = sum(
            int(x.argmax() != y.argmax()) for x, y in zip(p[a], p[b], strict=True)
        )
    return out


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    trainset = bank(part="train")
    panel = bank(part="panel")
    if {r["opening"] for r in trainset} & {r["opening"] for r in panel} or set(
        TEST
    ).intersection(r["opening"] for r in trainset + panel):
        raise ValueError("crossed split")
    if json.loads((PARENT / "complete.json").read_text())["weights"]["128"] != identity(
        PARENT / "step128"
    ):
        raise ValueError("stale inputs")
    data = {
        "input": config(),
        "menu_file": digest(BASE / "menus.jsonl"),
        "models": {k: train(k, trainset) for k in ARMS},
        "caps": sum(
            json.loads(ln)[-1] == "cap"
            for ln in (BASE / "menus.jsonl").read_text().splitlines()[1:]
        ),
    }
    for h in HEROES:
        for t in (9, 15):
            a, b = (
                [r for r in g if r["hero"] == h and r["dtype"] == t]
                for g in [trainset, panel]
            )
            data[f"{h}/{t}"] = {
                "train": describe(a),
                "panel": describe(b),
                "expected": evaluate(b),
            }
    OUT.write_text(encode(data) + "\n")


if __name__ == "__main__":
    main()
