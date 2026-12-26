"""From our joy-only PPO weights, controlled combat rehearsal then joint practice."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g26_train import checkpoint
from g39_model import Context
from g49_train import cycle, groups, read, reward
from g50_train import additions, stats
from g51_clean import model, policy
from g51_train import ROOT as OLD
from g51_train import examples
from v8_collect import digest

ROOT = Path("runs/g52")
STEPS = 136
N = (24, 6, 8)
FILES = (
    "g52_train.py",
    "g51_train.py",
    "g49_train.py",
    "g50_train.py",
    "g39_model.py",
    "g26_model.py",
    "v8_model.py",
    "GRAPH52_PLAN.md",
    "joyrm/settled30.py",
)


def valid(kind):
    k = np.asarray(kind)
    return bool((k == 17).any() and (k == 18).sum() == 1 and np.isin(k, (17, 18)).all())


def soft(x):
    w = np.exp(x - x.max())
    return w / w.sum()


def target(q, kind, temp=0.015):
    # Symmetric comparison between the conditional card policy and declining.
    if not valid(kind):
        raise ValueError("not a card or skip menu")
    card = np.asarray(kind) == 17
    mix = soft(q[card] / temp)
    accept = soft(np.array([q[card] @ mix, q[~card].item()]) / temp)[0]
    y = np.empty_like(q, dtype=float)
    y[card] = mix * accept
    y[~card] = 1 - accept
    return y


def logits(z, mask, kind, split):
    if split:
        cards = mask & (kind == 17)
        norm = torch.logsumexp(z.masked_fill(~cards, -torch.inf), dim=1)
        z = torch.where(cards, z - norm[:, None], z)
    return z.masked_fill(~mask, -1e7)


def start():
    m = model("pre51")
    p = policy("pre51")[0] / "scratch.pt"
    if digest(p) != m["tensor"]:
        raise ValueError("initialization")
    net = Context(True)
    delta = net.load_state_dict(torch.load(p, weights_only=True), strict=False)
    if delta.missing_keys != ["link"] or delta.unexpected_keys:
        raise ValueError("schema")
    return net, m


def train(net, streams, split, epochs):
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.005)
    rng = np.random.default_rng(522120)
    history = []
    for epoch in range(epochs):
        schedule = [cycle(g, STEPS * N[i // 2], rng) for i, g in enumerate(streams)]
        sums = [0.0] * (1 + int(len(streams) > 4))
        for j in range(STEPS):
            opt.zero_grad(set_to_none=True)
            for tower in range(len(sums)):
                rows = []
                for i in range(4) if tower == 0 else range(4, 6):
                    n = N[i // 2]
                    rows.extend(schedule[i][j * n : (j + 1) * n])
                b, e, _, mask = batch(rows)
                y = torch.nn.utils.rnn.pad_sequence(
                    [r["y"] for r in rows], batch_first=True
                )
                z = logits(net(b, e), mask, b.cls_kind, tower == 1 and split)
                loss = torch.nn.functional.cross_entropy(z, y)
                sums[tower] += loss.item()
                (loss / len(sums)).backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        history.append([v / STEPS for v in sums])
        print(split, epoch + 1, history[-1], flush=True)
    return history


def save(net, key, history, source):
    p = ROOT / key
    rec = {
        "key": key,
        "history": history,
        "source": source,
        "weights": checkpoint(net, p),
        "tensor": digest(p / "scratch.pt"),
        "files": {f: digest(Path(f)) for f in FILES},
        "link_norm": net.link.detach().norm().item(),
        "parameters": sum(x.numel() for x in net.parameters()),
    }
    (p / "training.json").write_text(encode(rec))


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    net, m = start()
    turns = list(examples("train"))
    for r in turns:
        q = np.asarray(r["pay"], float)
        top = (q == q.max()).astype(float)
        r["y"] = torch.tensor(
            0.65 * soft(q / 18.0) + 0.35 * top / top.sum(), dtype=torch.float32
        )
    combat = [
        [r for r in turns if r["hero"] == h and (r["dtype"] == 1) == main]
        for main in (True, False)
        for h in HEROES
    ]
    info = {
        "pre": m["tensor"],
        "bank": digest(OLD / "train/complete.json"),
        "groups": list(map(len, combat)),
    }
    print(info, flush=True)
    save(net, "combat", train(net, combat, False, 6), info)
    stock, src = read("train")
    draft = groups(
        [r for r in stock + additions() if r["dtype"] == 10 and valid(r["cls_kind"])]
    )[2:]
    for g in draft:
        for r in g:
            q = reward(r, "strict").mean(axis=0)
            r["y"] = torch.tensor(target(q, r["cls_kind"]), dtype=torch.float32)
    src = dict(
        info,
        stock=src["manifest"],
        late=stats(draft[0] + draft[1]),
        warm=digest(ROOT / "combat/scratch.pt"),
    )
    print(src, flush=True)
    for key in ("split", "flat"):
        net.load_state_dict(torch.load(ROOT / "combat/scratch.pt", weights_only=True))
        save(net, key, train(net, combat + draft, key == "split", 5), src)


if __name__ == "__main__":
    main()
