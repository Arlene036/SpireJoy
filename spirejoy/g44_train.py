"""Conservative pairwise updates using simulated alternative outcomes only."""

import json
import random
import shutil
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import softplus

from g26_eval import encode
from g26_model import batch
from g26_train import checkpoint
from g35_stage_audit import deltas, state
from g41_resume import make, require
from g44_data import OUT, PRE, folder, jobs, lock, path
from v8_collect import digest
from v9_data import decode

KINDS = {"draft": 10, "turn": 1, "choice": 2, "turn_clear": 1, "choice_clear": 2}
EPOCHS = 6
SIZE = 48


class Buffer:
    def __init__(self, p):
        self.p = p

    def read_bytes(self):
        return zlib.decompress(self.p.read_bytes())


def load(tag):
    f = folder(tag)
    if json.loads((f / "source.json").read_text()) != lock():
        raise ValueError("changed source")
    manifest = json.loads((f / "complete.json").read_text())
    tasks = jobs(tag)
    if manifest != {str(path(j)): digest(path(j)) for j in tasks}:
        raise ValueError("changed outcomes")
    rows = defaultdict(list)
    wins = 0
    caps = 0
    attempted = 0
    for i, j in enumerate(tasks):
        p = path(j)
        meta = json.loads(p.read_text())
        wins += meta["won"]
        caps += meta["cap"]
        attempted += meta["combat"] + meta["draft"]
        z = p.with_suffix(".z")
        if digest(z) != meta["digest"]:
            raise ValueError("changed tokens")
        for r in decode(Buffer(z)):
            m = meta["menus"].pop(str(r["index"]), None)
            if m:
                if r["dtype"] != m["kind"] or r["a"] != m["actual"]:
                    raise ValueError("wrong menu")
                r.update(m, case=i, hero=j[1])
                rows[m["kind"]].append(r)
        if meta["menus"]:
            raise ValueError("missing rows")
    return rows, {
        "roots": len(tasks),
        "wins": wins,
        "capped": caps,
        "attempted": attempted,
        "menus": sum(map(len, rows.values())),
        "full_branch_wins": sum(
            int(v[0]) for r in rows[10] for s in r["returns"] for v in s
        ),
        "manifest": digest(f / "complete.json"),
    }


def values(r, clear=False):
    x = np.asarray(r["returns"], dtype=np.float64)
    if (
        x.shape
        != (4 if r["kind"] == 10 else 2, r["n_classes"], 4 if r["kind"] == 10 else 3)
        or not np.isfinite(x).all()
    ):
        raise ValueError("incomplete returns")
    w = x[..., 0]
    if clear:
        return w
    if r["kind"] == 10:
        return (
            0.5 * (w + x[..., 1])
            + 0.5 * np.minimum(x[..., 2] / 10, 1)
            + 0.25 * np.minimum(x[..., 3], 2)
        )
    return 0.60 * w + 0.40 * x[..., 1]


def weights(q):
    diff = q[:, :, None] - q[:, None, :]
    return (diff > 1e-9).all(0) * diff.mean(0).clip(0, 0.25) / 0.25


def projection(rows, width):
    x = np.zeros((len(rows), width, 210), np.float32)
    for i, r in enumerate(rows):
        a = r["cont"][r["cls_tok"]].astype(np.float32)
        x[i, : len(a)] = a / np.maximum(1.0, np.linalg.norm(a, axis=1, keepdims=True))
    return torch.from_numpy(x)


def loss(z, old, mask, w):
    d = (z - old).masked_fill(~mask, 0.0)
    n = mask.sum(1)
    d = (d - d.sum(1, keepdim=True) / n[:, None]).masked_fill(~mask, 0.0)
    rank = (w * softplus((d[:, None, :] - d[:, :, None]) / 2)).sum((1, 2)) / (
        w > 0
    ).sum((1, 2)).clamp_min(1)
    return (rank + 0.0025 * d.square().sum(1) / n).mean()


def fit(name, data, info, root):
    k = KINDS[name]
    net, _ = make()
    net.load_state_dict(state(PRE))
    require(net, PRE)
    prefix = (
        ("build.", "norm.", "base.head_ooc.")
        if k == 10
        else ("base.blocks.1.", "base.norm.", "base.head_combat.")
    )
    names = {
        n
        for n, p in net.named_parameters()
        if p.requires_grad_(n.startswith(prefix)).requires_grad
    }
    pars = [p for p in net.parameters() if p.requires_grad]
    groups = [{"params": pars, "lr": 0.0005}]
    coef = torch.nn.Parameter(torch.zeros(210), requires_grad=k == 2)
    if k == 2:
        groups.append({"params": [coef], "lr": 0.07})
    opt = torch.optim.Adam(groups, eps=1e-6)
    chunks = []
    rows = sorted(data[k], key=lambda r: r["n_tok"])
    error = 0.0
    pairs = 0
    active = 0
    for j in range(0, len(rows), SIZE):
        piece = rows[j : j + SIZE]
        b, e, old, mask = batch(piece)
        w = torch.zeros(len(piece), old.shape[1], old.shape[1])
        for i, r in enumerate(piece):
            gap = weights(values(r, name.endswith("_clear")))
            active += int(gap.any())
            pairs += int((gap > 0).sum())
            w[i, : len(gap), : len(gap)] = torch.from_numpy(gap)
        x = projection(piece, old.shape[1]) if k == 2 else None
        with torch.no_grad():
            error = max(error, float((net(b, e) - old)[mask].abs().max()))
        chunks.append((b, e, old, mask, w, x))
    if not error < 5e-4:
        raise ValueError((name, error, active))
    rng = random.Random(4407)
    history = []
    for ep in range(EPOCHS if active else 0):
        rng.shuffle(chunks)
        total = 0.0
        for b, e, old, mask, w, x in chunks:
            opt.zero_grad(set_to_none=True)
            z = net(b, e)
            if x is not None:
                z = z + x @ coef
            cost = loss(z, old, mask, w)
            cost.backward()
            torch.nn.utils.clip_grad_norm_([*pars, coef], 0.5, error_if_nonfinite=True)
            opt.step()
            total += float(cost.detach()) * len(old)
        history.append(total / len(rows))
        print(name, ep + 1, history[-1], flush=True)
    out = root / name
    hashes = checkpoint(net, out)
    numeric = None
    if k == 2:
        (out / "numeric.json").write_text(encode(coef.tolist()))
        numeric = digest(out / "numeric.json")
    record = {
        "name": name,
        "source": info,
        "trainer": digest(Path(__file__)),
        "menus": len(rows),
        "actions": sum(r["n_classes"] for r in rows),
        "active": active,
        "pairs": pairs,
        "epochs": len(history),
        "steps": len(history) * len(chunks),
        "max_error": error,
        "history": history,
        "model": hashes,
        "numeric": numeric,
        "numeric_nonzero": int(coef.count_nonzero()),
        "updated": deltas(state(PRE), state(out), names),
    }
    (out / "training.json").write_text(encode(record))
    print(name, active, pairs, error, record["updated"], flush=True)


def run(tag, targets):
    if tag not in ("train", "pilot"):
        raise ValueError("invalid split")
    root = OUT if tag == "train" else OUT / "quick"
    rows, info = load(tag)
    print(info, flush=True)
    if info["wins"] or info["full_branch_wins"]:
        raise ValueError("win-only comparator requires separate training")
    if "turn" in targets:
        same = root / "unchanged"
        same.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PRE / "combat.e2ew", same / "combat.e2ew")
        (same / "numeric.json").write_text(encode([0.0] * 210))
    for name in targets:
        fit(name, rows, info, root)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or list(KINDS))
