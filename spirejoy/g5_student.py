"""Separate graph-memory experiment. No demonstrations, decisions or reward labels.

The full fit tests recall of the authored graph. The blind fit withholds both
directions of each test pair. Only the former is exported to the local runner.
"""

from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g5_probe import shifted
from g5_run import OUT, ROLES, digest, inputs, offsets, write
from kg_fit import parent
from kg_panel import fixed
from kg_run import weights

DEST = Path("results/graph5-memory.json")
WEIGHTS = OUT / "memory.npz"
DIM = 32
SLOTS = 5


def build_data(graph, net):
    import torch

    src = sorted(graph["sources"])
    names = src + sorted(
        {t for groups in graph["sources"].values() for g in groups for t in g}
        - set(src)
    )
    ids = {key: v for v, (t, key) in load_vocab().items() if t == "card"}
    vids = [ids[s] for s in names]
    m = len(names)
    y = torch.zeros(m, SLOTS, m)
    for i, s in enumerate(src):
        for j, g in enumerate(graph["sources"][s]):
            for t in g:
                y[i, j, names.index(t)] = 1
    # Frozen policy features. No outcome, card priority or video labels.
    x = torch.cat(
        [
            torch.nn.functional.normalize(u[vids].detach(), dim=1)
            for u in (net.ids.weight, net.prior)
        ],
        dim=1,
    )
    x = x * x.size(1) ** 0.5
    meta = {
        "names": names,
        "nsource": len(src),
        "eligible": np.array([str(v) in graph["targets"] for v in vids]),
        "vids": vids,
    }
    return x, y, meta


def learn(x, y, mask):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits as bce

    torch.manual_seed(58414)
    q = torch.nn.Linear(x.shape[1], DIM * SLOTS)
    k = torch.nn.Linear(x.shape[1], DIM)
    opt = torch.optim.AdamW([*q.parameters(), *k.parameters()], lr=0.003)
    # Each source has at most five functional groups. Slots have no scalar utility.
    for _ in range(180):
        opt.zero_grad(set_to_none=True)
        pred = q(x).view(len(x), SLOTS, DIM) @ k(x).T / DIM**0.5
        loss = bce(pred, y, reduction="none", pos_weight=torch.tensor(12.0))
        (loss * mask[:, None, :]).mean().backward()
        opt.step()
    return q(x).view(len(x), SLOTS, DIM).detach().numpy(), k(x).detach().numpy()


def reconstruct(q, k, meta):
    hit = (q @ k.T) > 0
    src = {}
    for i, s in enumerate(meta["names"][: int(meta["nsource"])]):
        src[str(s)] = [
            [str(meta["names"][j]) for j in np.flatnonzero(g)]
            for g in hit[i]
            if g.any()
        ]
    return {
        "sources": src,
        "targets": {
            str(i): str(s)
            for i, s, ok in zip(
                meta["vids"], meta["names"], meta["eligible"], strict=True
            )
            if ok
        },
    }


def restore(path):
    with np.load(path, allow_pickle=False) as data:
        return reconstruct(data["q"], data["k"], data)


def accuracy(hit, gold, mask):
    p = hit.any(1) & mask
    y = gold.any(1) & mask
    return {
        "pairs": int(mask.sum()),
        "existing": int(y.sum()),
        "recalled": int((p & y).sum()),
        "extra": int((p & ~y).sum()),
        "slot_errors": int(((hit != gold) & mask[:, None, :]).sum()),
    }


def comparison(student):
    # Only compute the reference after the student's prediction.
    data = list(fixed())

    def predict(g):
        return np.array(
            [offsets(d, r["opts"], g, r["act"], "both") for _, _, _, r, d, _ in data]
        )

    z = np.load(OUT / "both5.npy")
    predicted = predict(student)
    direct = predict(inputs())
    m = shifted(z, predicted).argmax(-1)
    t = shifted(z, direct).argmax(-1)
    a = z.argmax(-1)
    out = {}
    for h in ROLES:
        ix = np.array([row[0] == h for row in data])
        out[h] = {
            "menus": int(ix.sum()),
            "teacher_changes": int(((t != a) & ix).sum()),
            "retained_changes": int(((t != a) & (t == m) & ix).sum()),
            "disagree": int(((m != t) & ix).sum()),
            "max_offset_error": float(abs(direct[ix] - predicted[ix]).max()),
        }
    return out


def main():
    import torch

    torch.set_num_threads(2)
    x, y, meta = build_data(inputs(), parent().base)
    pair = np.random.default_rng(2017).random((len(x), len(x))) < 0.2
    hold = np.triu(pair) | np.triu(pair, 1).T
    out = {"shape": list(x.shape), "policy": list(map(digest, weights("both5")))}
    for tag, mask in (("blind", hold), ("recall", np.zeros_like(hold))):
        q, k = learn(x, y, torch.from_numpy(~mask))
        out[tag] = accuracy(
            q @ k.T > 0, y.numpy().astype(bool), mask if tag == "blind" else ~mask
        )
        if tag == "recall":
            np.savez(WEIGHTS, q=q, k=k, **meta)
            graph = restore(WEIGHTS)
        else:
            graph = reconstruct(q, k, meta)
        out[tag]["panel"] = comparison(graph)
        print(tag, out[tag], flush=True)
    write(DEST, out)


if __name__ == "__main__":
    main()
