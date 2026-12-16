"""Train from scratch on simulator forks and on-policy runs only."""

import json
import random
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from effect_rules import DATA
from panel import check
from v2_env import ROLES, ROOT, batch, load, run, store
from v2_signal import future, stats
from v2_train import digest
from v4_data import FORK, TRAIN, D
from v4_net import BuildPolicy, features
from v4_signal import TARGETS, fights, later, summarize

VERSION = "simulation-v4.1"
AGENT = Path("target/release/examples/build_agent")
BATCH = 16


def guard(event, args):
    """Prevent accidental reads of older trajectories, labels or private exports."""
    if event != "open" or not isinstance(args[0], (str, Path)):
        return
    path = Path(args[0]).resolve()
    if path.is_relative_to(Path.home() / "Downloads"):
        raise PermissionError("Exports are for review only")
    if path.is_relative_to(Path("runs").resolve()):
        if path in {(ROOT / "entities.npy").resolve(), (DATA / "calls.json").resolve()}:
            return
        if path.is_relative_to(D.resolve()):
            rel = path.relative_to(D.resolve())
            if rel.parts[0] in {"train", "fork"} or str(rel) in {
                "progress.json",
                "training.json",
                "policy.part",
                "policy.pt",
            }:
                return
        raise PermissionError("Unapproved experiment data")


def inputs():
    check()
    return {
        "actor": digest(Path("net.e2ew")),
        "table": digest(ROOT / "entities.npy"),
        "effects": digest(DATA / "calls.json"),
        "protocol": VERSION,
    }


def fingerprint(model):
    h = sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def restore():
    obj = torch.load(D / "policy.pt", weights_only=True)
    model = BuildPolicy()
    model.load_state_dict(obj["state"])
    if obj["inputs"] != inputs() or obj["fingerprint"] != fingerprint(model):
        raise ValueError("Policy provenance mismatch")
    return model.eval()


def actor(model, seed=None):
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def act(c, p, h, past):
        scores, v, *_ = model(
            features(c, p, h, past, table=getattr(model, "entity_table", None))
        )
        lp = scores.log_softmax(-1)
        a = (
            int(scores.argmax())
            if seed is None
            else int(rng.choice(len(lp), p=scores.double().softmax(-1).numpy()))
        )
        p.update(new=scores.tolist(), logprob=lp[a].item(), v=v.tolist())
        return a

    return act


def sample(d, j, model=None):
    p = d["path"][j]
    return features(
        d["role"],
        p,
        d["trace"][: p["seen"]],
        d["path"][:j],
        table=getattr(model, "entity_table", None),
    )


def branches(d, c, s, producer):
    arms = [d, *d.get("siblings", [])]
    if d["producer"] != producer or (d["role"], d["seed"]) != (c, s):
        raise ValueError("Unexpected fork producer or seed")
    saved = [j for j, p in enumerate(d["path"]) if p.get("saved")]
    if len(saved) != int(len(arms) > 1):
        raise ValueError("Unexpected fork point")
    split = saved[0] if saved else None
    if split is not None:
        origin = d["path"][split]
        actions = sorted(e["path"][split]["selected"] for e in arms)
        if origin["type"] != 10 or actions != list(range(len(origin["actions"]))):
            raise ValueError("Missing or duplicated fork arm")
    for i, e in enumerate(arms):
        if (e["role"], e["seed"]) != (c, s) or e["outcome"] not in ("won", "lost"):
            raise ValueError("Invalid run")
        if any(
            p["teacher"] != p["selected"]
            for j, p in enumerate(e["path"])
            if not i or j != split
        ):
            raise ValueError("Unexpected action in frozen rollout")
        if i and (
            e["path"][split]["tokens"] != origin["tokens"]
            or e["trace"][: origin["seen"]] != d["trace"][: origin["seen"]]
        ):
            raise ValueError("Different fork states")
    return arms, split


def warm(model, source):
    rows = []
    ranks = []
    manifest = []
    for i, s in enumerate(FORK):
        for c in ROLES:
            f = D / "fork" / f"{c}-{s}.gz"
            d = load(f)
            arms, j = branches(d, c, s, source["actor"])
            manifest.append(digest(f))
            utilities = []
            for n, e in enumerate(arms):
                m = stats(e)
                if j is not None:
                    utilities.append((e["path"][j]["selected"], m["value"]))
                for l in range(j if n else 0, len(e["path"])):
                    p = e["path"][l]
                    y = future(e, p)
                    if y is not None:
                        rows.append(
                            (
                                sample(e, l, model),
                                p["selected"],
                                torch.tensor(y),
                                torch.tensor([m["win"], m["value"]]),
                            )
                        )
            if utilities:
                ranks.append(
                    (
                        sample(d, j, model),
                        torch.tensor([v for _, v in sorted(utilities)]),
                    )
                )
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    report = {
        "starts": len(manifest),
        "forks": len(ranks),
        "arms": sum(len(y) for x, y in ranks),
        "aux": len(rows),
        "manifest": sha256("".join(manifest).encode()).hexdigest(),
    }
    print("warm", report, flush=True)
    for epoch in range(3):
        random.shuffle(rows)
        losses = []
        for i, (x, a, y, t) in enumerate(rows):
            _, v, aux, _, _ = model(x)
            losses.append(F.mse_loss(aux[a], y) + 0.25 * F.mse_loss(v, t))
            if len(losses) == 48 or i + 1 == len(rows):
                update(model, opt, losses)
                losses = []
    opt = torch.optim.AdamW(model.policy.parameters(), lr=0.004)
    for _ in range(7):
        losses = []
        for x, r in ranks:
            logits, _, _, ref, _ = model(x)
            delta = logits - ref
            dif = (r[:, None] - r[None, :]).clamp_min(0)
            losses.append(
                (F.softplus(delta[None, :] - delta[:, None]) * dif).mean()
                + 0.018 * delta.square().mean()
            )
        update(model, opt, losses)
    return report


def update(model, opt, losses):
    model.zero_grad()
    loss = torch.stack(losses).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    opt.step()
    return loss.item()


def rollouts(model, seeds, workers=7):
    model.eval()
    stamp = fingerprint(model)
    sim = digest(AGENT)

    def one(c, s):
        path = D / "train" / stamp / f"{c}-{s}.gz"
        if not path.exists():
            d = run(
                c,
                s,
                actor(model, 2 * s + ROLES.index(c)),
                soft=s % 3 == 0,
                observe=True,
            )
            store(path, dict(d, producer=stamp, agent=sim))
        d = load(path)
        if (d["role"], d["seed"], d["producer"], d["agent"]) != (c, s, stamp, sim):
            raise ValueError("Wrong on-policy data")
        return c, s, d["outcome"]

    jobs = [(c, s) for s in seeds for c in ROLES]
    batch(one, jobs, workers)
    return [load(D / "train" / stamp / f"{c}-{s}.gz") for c, s in jobs]


def ppo(model, ds, *, no_kl=None):
    model.train()
    data = []
    counts = Counter()
    for d in ds:
        m = summarize(d)
        observed = fights(d)
        for r in observed:
            counts.update(k for k, v in zip(TARGETS, r[3], strict=True) if v)
        for j, p in enumerate(d["path"]):
            a = p["selected"]
            x = sample(d, j, model)
            with torch.no_grad():
                lp = model(x)[0].log_softmax(-1)[a].item()
            if abs(lp - p["logprob"]) > 1e-4:
                raise ValueError("Off-policy sample")
            data.append(
                (
                    x,
                    a,
                    lp,
                    m["value"] - p["v"][1],
                    torch.tensor([m["win"], m["value"]]),
                    future(d, p),
                    later(observed, p["seen"]),
                    24 / len(d["path"]),
                )
            )
    adv = np.array([t[3] for t in data])
    mu, std = float(adv.mean()), max(0.05, float(adv.std()))
    opt = torch.optim.AdamW(model.parameters(), lr=0.00035)
    report = {
        "episodes": len(ds),
        "decisions": len(data),
        "future_targets": sum(t[6] is not None for t in data),
        "positive_fights": dict(counts),
        "wins": sum(d["outcome"] == "won" for d in ds),
        "loss": [],
    }
    for _ in range(3):
        random.shuffle(data)
        means = []
        for start in range(0, len(data), 64):
            losses = []
            for x, a, old, advantage, target, y, z, w in data[start : start + 64]:
                score, v, aux, ref, engine = model(x)
                logp = score.log_softmax(-1)
                prob = logp.exp()
                ratio = (logp[a] - old).exp()
                gain = (advantage - mu) / std
                clip = -torch.minimum(ratio * gain, ratio.clamp(0.85, 1.15) * gain)
                # A disabled reference must not silently become a uniform KL.
                kl = (
                    0.0
                    if no_kl is not None and no_kl(x)
                    else (prob * (logp - ref.log_softmax(-1))).sum()
                )
                loss = (
                    clip
                    + 0.4 * F.mse_loss(v, target)
                    + 0.025 * kl
                    + 0.006 * (prob * logp).sum()
                )
                if y is not None:
                    loss = loss + 0.12 * F.mse_loss(aux[a], torch.tensor(y))
                if z is not None:
                    loss = loss + 0.20 * F.binary_cross_entropy_with_logits(
                        engine[a], torch.from_numpy(z)
                    )
                losses.append(w * loss)
            means.append(update(model, opt, losses))
        report["loss"].append(float(np.mean(means)))
    print("PPO", report, flush=True)
    return report


def main():
    sys.addaudithook(guard)
    torch.set_num_threads(1)
    torch.manual_seed(4013)
    random.seed(4014)
    source = inputs()
    model = BuildPolicy()
    summary = {
        "inputs": source,
        "initial": fingerprint(model),
        "parameters": sum(p.numel() for p in model.parameters()),
        "warm": warm(model, source),
        "ppo": [],
    }
    for start in range(0, len(TRAIN), BATCH):
        pre = fingerprint(model)
        ds = rollouts(model, TRAIN[start : start + BATCH])
        summary["ppo"].append(dict(ppo(model, ds), producer=pre))
        (D / "progress.json").write_text(json.dumps(summary, indent=2))
    summary["fingerprint"] = fingerprint(model)
    summary["agent"] = digest(AGENT)
    torch.save(
        {
            "inputs": source,
            "state": model.state_dict(),
            "fingerprint": summary["fingerprint"],
        },
        D / "policy.part",
    )
    (D / "policy.part").replace(D / "policy.pt")
    if fingerprint(restore()) != summary["fingerprint"]:
        raise ValueError("Export mismatch")
    (D / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("complete", summary["fingerprint"], flush=True)


if __name__ == "__main__":
    main()
