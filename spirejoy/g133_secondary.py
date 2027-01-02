"""Post-study feasibility check on second selections. Only held-menu evaluation.

Start with guard and keep all non-combat parameters frozen. No promotion or
reuse of development outcomes for training. Save this probe separately.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g133_pilot as bank
import g133_play as play
from g26_eval import encode
from g65_panel import paired
from g76_train import read_net
from g128_data import thaw
from g128_train import PRIVATE, draft_loss, features, logits, unpack
from g129_objective import calibrate, targets
from g130_train import bare
from g133_train import independent
from v8_collect import digest


def score_secondary(values, options):
    """As g129_objective.score, but four streams and two audit flags."""
    y = np.asarray(values, dtype=np.float64)
    if (
        y.shape != (bank.REPS, options, 8)
        or options < 2
        or not np.isfinite(y).all()
        or y.min() < 0
        or y.max() > 1.000001
    ):
        raise ValueError("invalid secondary outcomes")
    return y[:, :, :6].reshape(bank.REPS, options, 2, 3) @ np.array([0.3, 0.4, 0.3])


def dataset(ref):
    manifest = json.loads(bank.INDEX.read_text())
    if manifest["inputs"] != bank.origin():
        raise ValueError("changed secondary actor")
    data = defaultdict(list)
    seen = set()
    for job, hsh in zip(bank.jobs(), manifest["hashes"], strict=True):
        part, h, s = job
        path = bank.path(job)
        if digest(path) != hsh or (h, s) in seen:
            raise ValueError("bad sample")
        seen.add((h, s))
        d = bank.read(path)
        if tuple(d["job"]) != job:
            raise ValueError("changed decision")
        if "row" not in d:
            continue
        r = thaw(d["row"])
        q = score_secondary(d["values"], d["options"])
        if r["dtype"] != 2 or r["n_classes"] != len(q[0]):
            raise ValueError("wrong secondary menu")
        data[part, h].append((r, q))
    errors = Counter()
    batches = {}
    for key, rows in data.items():
        entries = []
        for j in range(0, len(rows), 16):
            entries.extend(
                features(ref, [r for r, _ in rows[j : j + 16]], True, errors)
            )
        batches[key] = [(c, q) for c, (_, q) in zip(entries, rows, strict=True)]
    return batches, errors, manifest["counts"]


def prepare(training):
    labels = []
    scales = {}
    for h, rows in training.items():
        scale = calibrate(q for _, q in rows)
        scales[h] = scale.tolist()
        for case, q in rows:
            p = case[-1].softmax(0).numpy()
            y = targets(q, p, scale)["joint"]
            labels.append((case, torch.tensor(y, dtype=torch.float32)))
    return labels, scales


def optimize(ref, examples):
    from copy import deepcopy

    net = deepcopy(ref)
    params = [
        v.requires_grad_(True)
        for n, v in net.named_parameters()
        if n.startswith(PRIVATE["combat"])
    ]
    opt = torch.optim.Adam(params, lr=0.0003, eps=1e-6)
    order = list(range(len(examples)))
    history = []
    for epoch in range(4):
        Random(133900 + epoch).shuffle(order)
        log = []
        for j in range(0, len(order), 16):
            rows, y = zip(*(examples[i] for i in order[j : j + 16]), strict=True)
            args, parent, pad = unpack(rows)
            opt.zero_grad(set_to_none=True)
            fork = draft_loss(
                logits(net, *args, True), pad, pad_sequence(y, batch_first=True)
            )
            anchor = draft_loss(
                bare(net, args), pad, independent(parent, args[-1], pad)
            )
            obj = (fork + anchor) * 0.5
            obj.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5, error_if_nonfinite=True)
            opt.step()
            log.append([fork.item(), anchor.item()])
        history.append({"steps": len(log), "loss": np.mean(log, axis=0).tolist()})
    delta = [
        k
        for k, v in net.state_dict().items()
        if not torch.equal(v, ref.state_dict()[k])
    ]
    if not delta or any(not k.startswith(PRIVATE["combat"]) for k in delta):
        raise ValueError("invalid update")
    return net, history, delta


@torch.no_grad()
def evaluate(net, rows):
    data = defaultdict(list)
    for i in range(0, len(rows), 16):
        group = rows[i : i + 16]
        args, old, mask = unpack([r for r, _ in group])
        p = old.masked_fill(mask, -1e7).softmax(1)
        new = logits(net, *args, True).masked_fill(mask, -1e7).softmax(1)
        for j, (r, q) in enumerate(group):
            change = (new[j] - p[j])[: len(q[0])].numpy()
            data["top_changed"].append(int(new[j].argmax() != p[j].argmax()))
            data["tv"].append(float(np.abs(change).sum() / 2))
            data["value"].append(float(change @ q.mean(0)[:, 1]))
            data["progress"].append(float(change @ q.mean(0)[:, 0]))
            data["sharp"].append(int(float(p[j].max()) >= 0.995))
    return {"n": len(rows), "metrics": {k: paired(v) for k, v in data.items()}}


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ref = read_net(play.folder(play.ARMS["guard"])).requires_grad_(False)
    data, errors, counts = dataset(ref)
    training, scales = prepare(
        {h: rows for (tag, h), rows in data.items() if tag == "train"}
    )
    net, log, delta = optimize(ref, training)
    check, logs, _ = optimize(ref, training)
    if logs != log or any(
        not torch.equal(v, check.state_dict()[k]) for k, v in net.state_dict().items()
    ):
        raise ValueError("probe not reproducible")
    path = bank.ROOT / "probe.pt"
    torch.save(net.state_dict(), path)
    inputs = [
        path,
        bank.INDEX,
        "g133_secondary.py",
        "g133_pilot.py",
        "g128_train.py",
        "g129_objective.py",
        "g130_train.py",
        "g133_train.py",
    ]
    doc = {
        "files": {str(p): digest(Path(p)) for p in inputs},
        "actor": play.stamp("guard"),
        "errors": errors,
        "counts": counts,
        "scale": scales,
        "changes": delta,
        "epochs": log,
    }
    for (tag, h), rows in data.items():
        doc[tag + "/" + h] = evaluate(net, rows)
        print(tag, h, doc[tag + "/" + h], flush=True)
    Path("results/graph133-secondary.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
