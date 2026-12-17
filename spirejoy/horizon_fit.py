"""Joint build and combat PPO plus the categorical expected return of fork menus."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from duet_reward import Duet
from horizon_collect import ARCHIVE, BINARY, ROOT, TRAIN, audit_prefix, tasks
from horizon_reward import bonus, engine, split
from pulse_reward import REFERENCE
from soft_fit import actor_files
from switch_collect import ALT
from switch_fit import restore
from tempo_data import SEED, choose, ppo_targets
from v9_collect import ACTOR, ROLES, digest, read
from v9_data import load_parent

ARMS = ("binary", "finale", "horizon")
DRAWS = 768
STEPS = 3


def manifest(label):
    return {
        "input": digest(ALT / "joint.pt"),
        "simulator": digest(ACTOR),
        "collector": digest(BINARY) if label == "horizon" else None,
        "reference": digest(REFERENCE),
        "sources": {
            name: digest(Path(name + ".py"))
            for name in (
                "horizon_fit",
                "horizon_reward",
                "horizon_collect",
                "duet_reward",
                "cascade_reward",
                "reprise_reward",
                "pulse_reward",
                "v9_train",
            )
        },
        "draws_per_stratum": DRAWS,
        "steps": STEPS,
        "seed": SEED,
    }


def archive():
    audit_prefix("train")
    for s in TRAIN:
        for role in ROLES:
            yield role, s, read(ARCHIVE / "train" / f"{role}-{s}.gz")


def sample(extended):
    bins = defaultdict(list)
    menus = []
    counts = Counter()
    stamp = sha256()
    extra = sha256()
    for role, seed, games in tasks() if extended else archive():
        rule = Duet(role)
        path = ARCHIVE / "train" / f"{role}-{seed}.gz"
        for ext in (".gz", ".bin", ".bin.h"):
            stamp.update(bytes.fromhex(digest(path.with_suffix(ext))))
        if extended:
            extra.update(bytes.fromhex(digest(ROOT / "train" / path.name)))
        states, rows, episodes, grids = load_parent(
            (role, seed, path), None, taste=rule
        )
        ends = np.array([e[1] for e in episodes])
        targets = {}
        for seq, g in enumerate(games):
            if not seq:
                continue
            i, _, rep, a, _ = g["fork"]
            w, j = episodes[seq][2:4]
            if extended and w:
                prior, _ = split(g)
                j = bonus(g["won"], j, [engine(b) for b in prior])
            grids[i][rep, a, 1] = j
            targets[seq] = np.array([w, j, j])
            counts["suffixes"] += 1
            counts["wins"] += int(w)
        for i, grid in grids.items():
            counts["menus"] += 1
            counts["options"] += grid.shape[1]
            menus.append((role, rows[i], grid))
        for i, r in rows.items():
            if not r["sample"] or i < ends[0]:
                continue
            seq = int(ends.searchsorted(i, side="right"))
            root, act, *_ = games[seq]["fork"]
            if i == root or seq == 0 or i < games[seq]["start"]:
                raise ValueError("forced or prefix row entered PPO")
            t = r["is_combat"]
            item = dict(
                r, h=states["h"][i].copy(), outcome=targets[seq], key=(role, seed, i)
            )
            bins[role, t].append((act, (seed, root), seq, item))
    rng = np.random.default_rng(SEED)
    groups = {}
    ids = []
    for role in ROLES:
        for t in (False, True):
            xs = choose(bins[role, t], DRAWS, rng)
            ids.extend(r["key"] for r in xs)
            groups[role, t, True] = xs
    if counts["suffixes"] != 4 * counts["options"]:
        raise ValueError("incomplete intervention")
    info = dict(
        counts,
        parents=2 * len(TRAIN),
        draws=len(ids),
        unique=len(set(ids)),
        archive=stamp.hexdigest(),
        sample=sha256(json.dumps(ids).encode()).hexdigest(),
    )
    return groups, menus, info, extra.hexdigest() if extended else None


def expected(model, menus, alpha):
    """Use all legal options at a root, never an off-policy action likelihood."""
    import torch

    from v8_model import pack
    from v8_train import chunks

    losses = []
    for role in ROLES:
        rows = []
        for k, r, y in menus:
            if role == k and r["n_classes"] > 1:
                q = y.mean(0) @ [1 - alpha, alpha]
                rows.append(dict(r, q=q - q.mean()))
        if not rows:
            raise ValueError("missing multi-action root")
        for batch in chunks(rows, 16):
            z = model(pack(batch), False)[0]
            for r, logits in zip(batch, z, strict=True):
                q = torch.as_tensor(r["q"], dtype=z.dtype)
                losses.append(-(logits[: len(q)].softmax(0) @ q) / (2 * len(rows)))
    loss = torch.stack(losses).sum()
    grads = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
    return {
        k: g
        for (k, _), g in zip(model.named_parameters(), grads, strict=True)
        if g is not None
    }, float(loss.detach())


def validated(label):
    folder = ROOT / label
    d = json.loads((folder / "summary.json").read_text())
    if (
        label not in ARMS
        or d["label"] != label
        or d["config"] != manifest(label)
        or d["actors"] != list(map(digest, actor_files(folder)))
        or len(d["updates"]) != STEPS
        or d["alpha"] != (0.0 if label == "binary" else 0.8)
        or (label == "horizon") != bool(d["traces"])
        or any(
            not -1e-6 <= x["shift"]["kl"] <= 0.03 or x["ppo"]["draws"] != 4 * DRAWS
            for x in d["updates"]
        )
    ):
        raise ValueError("changed experiment or incomplete training")
    return d


def fit(label, data):
    import torch

    from v9_train import merge, post_menu, ppo

    xs, menus, info, extra = data
    if (label == "horizon") != bool(extra):
        raise ValueError("unexpected early evidence")
    torch.manual_seed(SEED)
    model, opt = restore()
    alpha = 0.0 if label == "binary" else 0.8
    # The quality column is set identically in both slots for this experiment.
    batches = ppo_targets(model, xs, "win" if not alpha else "duet")
    guard = [
        (k, r, None)
        for (k, t, _), rows in batches.items()
        if not t
        for r in rows
        if r["dtype"] == 10 and r["n_classes"] > 1
    ]
    if not guard:
        raise ValueError("missing on-policy reward menus")
    updates = []
    for step in range(STEPS):
        p = ppo(model, batches, alpha, replay=step > 0)
        grads, f = expected(model, menus, alpha)
        norms = merge(model, opt, grads)
        shift = post_menu(model, guard)
        if not -1e-6 <= shift["kl"] <= 0.03:
            raise ValueError("PPO KL limit")
        updates.append({"ppo": p, "expected_loss": f, "merge": norms, "shift": shift})
        print(label, step + 1, shift, flush=True)
    folder = ROOT / label
    folder.mkdir(exist_ok=True)
    files = actor_files(folder)
    model.export(files[0], False, label)
    model.export(files[1], True, label)
    model.export(files[2], False, label, draft=True)
    torch.save(
        {"model": model.state_dict(), "optimizer": opt.state_dict()},
        folder / "joint.pt",
    )
    d = {
        "label": label,
        "alpha": alpha,
        "updates": updates,
        "guard": len(guard),
        "training": info,
        "traces": extra,
        "config": manifest(label),
        "actors": list(map(digest, files)),
    }
    (folder / "summary.json").write_text(json.dumps(d, indent=2, allow_nan=False))
    validated(label)


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser()
    cli.add_argument("labels", nargs="+", choices=ARMS)
    a = cli.parse_args()
    torch.set_num_threads(2)
    shared = None
    for tag in a.labels:
        if tag == "horizon" or shared is None or shared[-1]:
            shared = sample(tag == "horizon")
        print(tag, shared[2], flush=True)
        fit(tag, shared)
