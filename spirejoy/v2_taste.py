"""Ablation using only situated, explicit objections. Never infer an alternative label."""

import json
import random
from collections import Counter

import torch

from v2_env import ROOT, load
from v2_train import restore, sample, save


# (case, zero-based decision in verified replay, floor, rejected action index).
def examples():
    data = []
    for seed, j, floor, a in json.loads((ROOT / "objections.json").read_text()):
        d = load(ROOT / "review" / f"Silent-{seed}.gz")
        p = d["path"][j]
        assert p["selected"] == a and p["floor"] == floor and p["type"] == 10
        data.append((sample(d, j), a, seed))
    return data


def fit(name, save_as):
    model = restore(name)
    rows = examples()
    counts = Counter(s for _, _, s in rows)
    replay = []
    rng = random.Random(1928)
    paths = sorted((ROOT / "train_warm").glob("*.gz"))
    for path in paths:
        d = load(path)
        for j, p in enumerate(d["path"]):
            if p["type"] == 10 or rng.random() < 0.15:
                x = sample(d, j)
                with torch.no_grad():
                    ref = model(x)[0].log_softmax(-1)
                replay.append((x, ref))
    # Keep the policy close on unrelated states. The full deck and relics are queried.
    params = list(model.body.parameters()) + list(model.policy.parameters())
    opt = torch.optim.AdamW(params, lr=0.002)
    for i in range(15):
        negatives = []
        for x, a, s in rows:
            logits = model(x)[0]
            other = torch.cat((logits[:a], logits[a + 1 :]))
            # Equal weight for each annotated game, not each complaint.
            negatives.append(
                (torch.logsumexp(logits, 0) - torch.logsumexp(other, 0)) / counts[s]
            )
        keep = []
        for x, ref in rng.sample(replay, 40):
            lp = model(x)[0].log_softmax(-1)
            keep.append(((ref - lp) * ref.exp()).sum())
        loss = torch.stack(negatives).sum() / len(counts) + 5 * torch.stack(keep).mean()
        model.zero_grad()
        loss.backward()
        opt.step()
    save(model, save_as)


if __name__ == "__main__":
    torch.set_num_threads(1)
    fit("p2", "local")
