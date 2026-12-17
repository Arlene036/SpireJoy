"""Separate the frozen PPO projection and learned readout on public held-out inputs."""

import gzip
import json
from collections import Counter, defaultdict

import numpy as np

from accord_fit import ARMS
from accord_trial import ROOT, actors
from effect_rules import load_vocab
from replica_probe import scores
from v5_report import CARDS
from v9_collect import ROLES, digest


def decompose(role, rows, prior, full):
    vocab = load_vocab()
    groups = defaultdict(Counter)
    for r, x, y in zip(rows, prior, full, strict=True):
        p = np.asarray(x)
        d = np.asarray(y) - p
        top = p.argmax()
        indices = defaultdict(list)
        for i, (kind, token) in enumerate(r["opts"]):
            if kind == 18:
                indices["SKIP"].append(i)
            elif kind == 17:
                name = vocab[token][1].removesuffix("_CARD")
                if name in CARDS[role]:
                    indices[name].append(i)
        for name, idx in indices.items():
            q = groups[name]
            q.update(
                offers=1,
                prior=int(top in idx),
                full=int(np.argmax(y) in idx),
                correction=int(d.argmax() in idx),
            )
            if top not in idx:
                # Follow the best original candidate of this type.
                j = idx[np.argmax(p[idx])]
                lift = float(d[j] - d[top])
                q.update(
                    non_top=1,
                    positive=int(lift > 1e-5),
                    gap=float(p[top] - p[j]),
                    lift=lift,
                )
    return dict(groups)


def attach(
    *,
    root=ROOT,
    actor_fn=actors,
    arms=ARMS,
    branches=(("accord", "rules"), ("paired_win", "binary")),
):
    import torch

    from v8_fork import TEST, path
    from v8_fork_replay import screens
    from v8_model import read_policy

    torch.set_num_threads(2)
    file = root / "probe.json"
    probe = json.loads(file.read_text())
    out = {}
    for role in ROLES:
        rows = []
        for s in TEST:
            f = path("fork", role, s)
            with gzip.open(f) as stream:
                rows.extend(screens(f.with_suffix(".screens.gz"), json.load(stream)))
        rows.sort(key=lambda r: r["n_tok"])
        out[role] = {}
        for label, alias in branches:
            obj = arms[label][0]
            p = actor_fn(label)[-1]
            if probe["actors"][alias] != digest(p):
                raise ValueError("different policy")
            net = read_policy(p)[0].eval()
            full = scores(net, rows)
            saved = torch.load(
                root / ("joint-" + obj + ".pt"), map_location="cpu", weights_only=True
            )
            old = saved["model"]["draft_out.weight"]
            if not torch.equal(old + saved["correction"], net.head_ooc.out.weight):
                raise ValueError("inconsistent folded readout")
            with torch.no_grad():
                net.head_ooc.out.weight.copy_(old)
            results = decompose(role, rows, scores(net, rows), full)
            rates = probe["same"][role]["strata"]["rates"]
            for card in CARDS[role]:
                if (
                    results[card]["full"] != rates[card][alias]
                    or results[card]["offers"] != rates[card]["offers"]
                ):
                    raise ValueError("fixed input count mismatch")
            out[role][label] = results
    probe["margins"] = out
    file.write_text(json.dumps(probe, indent=2, allow_nan=False))


if __name__ == "__main__":
    attach()
