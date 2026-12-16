"""Train a residual policy over legal build decisions, then evaluate greedily."""

import json
import random
import sys
from hashlib import sha256

import numpy as np
import torch
import torch.nn.functional as F

from v2_env import DEV, ROLES, ROOT, TEST, batch, load, run, store
from v2_net import Adapter, encode
from v2_signal import future, stats

TRAIN = tuple(random.Random(32187).sample(range(16000000, 17000000), 4096))


def sample(d, j):
    p = d["path"][j]
    return encode(d["role"], p, d["trace"][: p["seen"]], d["path"][:j])


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def save(model, name):
    dst = ROOT / f"{name}.pt"
    torch.save(
        {
            "state": model.state_dict(),
            "features": digest(ROOT / "entities.npy"),
            "actor": digest(ROOT.parent.parent / "net.e2ew"),
            "pilot": True,
            "open_draft": model.open_draft,
        },
        dst.with_suffix(".part"),
    )
    dst.with_suffix(".part").replace(dst)
    print("saved", name, digest(dst), flush=True)


def restore(name):
    data = torch.load(ROOT / f"{name}.pt", weights_only=True)
    if data["features"] != digest(ROOT / "entities.npy") or data["actor"] != digest(
        ROOT.parent.parent / "net.e2ew"
    ):
        raise ValueError("Mismatched inputs")
    model = Adapter()
    model.open_draft = data.get("open_draft", False)
    model.load_state_dict(data["state"])
    return model


def actor_for(model, seed=None):
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def act(c, p, hist, past):
        scores, v, _, _ref = model(encode(c, p, hist, past))
        lp = scores.log_softmax(-1)
        a = (
            int(scores.argmax())
            if seed is None
            else int(
                rng.choice(
                    len(scores),
                    p=lp.exp().numpy().astype(float) / lp.exp().double().sum().item(),
                )
            )
        )
        p.update(logprob=lp[a].item(), v=v.tolist(), new=scores.tolist())
        return a

    return act


def generate(model, name, roles_seeds, learn, jobs):
    model.eval()
    h = digest(ROOT / f"{name}.pt")

    def one(c, s):
        directory = ROOT / (
            ("train_" if learn else "dev_" if s in DEV else "test_") + name
        )
        path = directory / f"{c}-{s}.gz"
        if not path.exists():
            d = run(
                c,
                s,
                actor_for(model, 2 * s + ROLES.index(c) if learn else None),
                soft=learn and s % 3 == 0,
            )
            d["hash"] = h
            store(path, d)
        d = load(path)
        assert d["hash"] == h and (d["role"], d["seed"]) == (c, s)
        return c, s, d["outcome"], sum(p["teacher"] != p["selected"] for p in d["path"])

    batch(one, roles_seeds, jobs)


def warm():
    # Off-policy forks enter auxiliary prediction and the within-state ranking loss only.
    model = Adapter()
    op = torch.optim.AdamW(model.parameters(), lr=0.0015)
    obs = []
    siblings = []
    for f in sorted((ROOT / "fork").glob("*.gz")):
        d = load(f)
        episodes = [d] + d.get("siblings", [])
        for n, e in enumerate(episodes):
            m = stats(e)
            start = (
                0
                if n == 0
                else next(j for j, p in enumerate(e["path"]) if p.get("saved"))
            )
            for j in range(start, len(e["path"])):
                p = e["path"][j]
                y = future(e, p)
                if y is not None:
                    obs.append(
                        (
                            sample(e, j),
                            p["selected"],
                            torch.tensor(y),
                            torch.tensor([m["win"], m["value"]]),
                        )
                    )
        if len(episodes) > 1:
            j = next(j for j, p in enumerate(d["path"]) if p.get("saved"))
            utilities = torch.zeros(len(episodes))
            for e in episodes:
                utilities[e["path"][j]["selected"]] = stats(e)["value"]
            siblings.append((sample(d, j), utilities))
    assert len(siblings) >= 8
    print("auxiliary", len(obs), "forks", len(siblings), flush=True)
    for epoch in range(3):
        random.shuffle(obs)
        ms = []
        for offset in range(0, len(obs), 48):
            losses = []
            for x, a, y, target in obs[offset : offset + 48]:
                _, v, pred, _ = model(x)
                losses.append(F.mse_loss(pred[a], y) + 0.25 * F.mse_loss(v, target))
            loss = torch.stack(losses).mean()
            op.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            op.step()
            ms.append(loss.item())
        print("auxiliary loss", np.mean(ms), flush=True)
    # Fit local rank residual relative to the frozen scores, with conservative shrinkage.
    opt = torch.optim.AdamW(model.policy.parameters(), lr=0.004)
    for epoch in range(7):
        losses = []
        for x, reward in siblings:
            logits, _, _, ref = model(x)
            delta = logits - ref
            diff = reward[:, None] - reward[None, :]
            losses.append(
                (F.softplus(delta[None, :] - delta[:, None]) * diff.clamp_min(0)).mean()
                + 0.018 * delta.square().mean()
            )
        model.zero_grad()
        torch.stack(losses).mean().backward()
        opt.step()
    save(model, "warm")


def ppo(model, ds):
    model.train()
    data = []
    for d in ds:
        m = stats(d)
        for j, p in enumerate(d["path"]):
            x = sample(d, j)
            a = p["selected"]
            with torch.no_grad():
                lp = model(x)[0].log_softmax(-1)[a].item()
            assert abs(lp - p["logprob"]) < 1e-4
            data.append(
                (
                    x,
                    a,
                    p["logprob"],
                    m["value"] - p["v"][1],
                    torch.tensor([m["win"], m["value"]]),
                    future(d, p),
                    1 / len(d["path"]),
                )
            )
    adv = np.array([s[3] for s in data])
    mu, std = float(adv.mean()), float(adv.std())
    print(
        "PPO decisions", len(data), "wins", sum(stats(d)["win"] for d in ds), flush=True
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.00035)
    for epoch in range(3):
        random.shuffle(data)
        ratios = []
        for start in range(0, len(data), 64):
            losses = []
            for x, a, old, advantage, target, y, weight in data[start : start + 64]:
                logits, v, aux, ref = model(x)
                logp = logits.log_softmax(-1)
                prob = logp.exp()
                ratio = (logp[a] - old).exp()
                ratios.append(ratio.item())
                gain = (advantage - mu) / max(0.05, std)
                clip = -torch.min(ratio * gain, ratio.clamp(0.85, 1.15) * gain)
                kl = (prob * (logp - ref.log_softmax(-1))).sum()
                loss = (
                    clip
                    + 0.4 * F.mse_loss(v, target)
                    + 0.025 * kl
                    + 0.006 * (prob * logp).sum()
                )
                if y is not None:
                    loss = loss + 0.12 * F.mse_loss(aux[a], torch.tensor(y))
                losses.append(loss * weight * 24)
            opt.zero_grad()
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.45)
            opt.step()
        print("clip fraction", np.mean(np.abs(np.array(ratios) - 1) > 0.15), flush=True)
    return model


def train(start, n, offset, count, jobs):
    name = start
    for i in range(offset, offset + n):
        model = restore(name)
        cases = [(c, s) for s in TRAIN[i * count : (i + 1) * count] for c in ROLES]
        generate(model, name, cases, True, jobs)
        ds = [load(ROOT / f"train_{name}/{c}-{s}.gz") for c, s in cases]
        model = ppo(model, ds)
        name = f"p{i + 1}"
        save(model, name)


if __name__ == "__main__":
    torch.set_num_threads(1)
    random.seed(552)
    torch.manual_seed(121)
    cmd, *args = sys.argv[1:]
    if cmd == "warm":
        warm()
    elif cmd == "train":
        train(args[0], *map(int, args[1:]))
    elif cmd in ("dev", "test"):
        name, n, jobs = args
        seeds = (DEV if cmd == "dev" else TEST)[: int(n)]
        generate(
            restore(name),
            name,
            [(c, s) for s in seeds for c in ROLES],
            False,
            int(jobs),
        )
    elif cmd == "play":
        name, role, seed = args
        assert role in ROLES
        d = run(role, int(seed), actor_for(restore(name)))
        store(ROOT / f"play/{name}-{role}-{seed}.gz", d)
        print(json.dumps(dict(stats(d), deck=d["deck"])))
    else:
        raise ValueError(cmd)
