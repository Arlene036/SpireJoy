"""Audit the accessible choices under all nonnegative readout mixtures."""

import gzip
import json
from collections import Counter, defaultdict

import numpy as np

from effect_rules import load_vocab
from orbit_trial import ROOT, actors
from replica_probe import scores
from v5_report import CARDS
from v9_collect import ROLES, digest


def attainable(old, residual):
    """For each option intersect all half-intervals on the unit mixing segment."""
    p, r = np.asarray(old, dtype=float), np.asarray(residual, dtype=float)
    if p.ndim != 1 or r.shape != p.shape or not p.size or not np.isfinite([p, r]).all():
        raise ValueError("unaligned projections")
    out = []
    for i in range(len(p)):
        # Score is r + x * (p - r). Ties count in favor of the option.
        gap = r - r[i]
        gain = (p[i] - r[i]) - (p - r)
        lower = max([0.0, *[g / t for g, t in zip(gap, gain, strict=True) if t > 0]])
        upper = min([1.0, *[g / t for g, t in zip(gap, gain, strict=True) if t < 0]])
        out.append(bool(lower <= upper and not np.any((gain == 0) & (gap > 0))))
    return out


def audit():
    import torch

    from v8_fork import TEST, path
    from v8_fork_replay import screens
    from v8_model import read_policy

    torch.set_num_threads(2)
    p = actors("orbit")[-1]
    probe = json.loads((ROOT / "probe.json").read_text())
    assert probe["actors"]["rules"] == digest(p)
    net = read_policy(p)[0].eval()
    saved = torch.load(ROOT / "joint-reprise.pt", map_location="cpu", weights_only=True)
    prior = saved["model"]["draft_out.weight"]
    correction = saved["correction"]
    combined = prior + correction
    if not torch.equal(combined, net.head_ooc.out.weight):
        raise ValueError("unmatched export")
    out = {"actor": digest(p), "roles": {}}
    vocab = load_vocab()
    for role in ROLES:
        rows = []
        for s in TEST:
            f = path("fork", role, s)
            with gzip.open(f) as stream:
                rows.extend(screens(f.with_suffix(".screens.gz"), json.load(stream)))
        rows.sort(key=lambda r: r["n_tok"])

        def predict(weight, rows=rows):
            with torch.no_grad():
                net.head_ooc.out.weight.copy_(weight)
            return scores(net, rows)

        old, full = predict(prior), predict(combined)
        stats = defaultdict(Counter)
        for menu, x, y in zip(rows, old, full, strict=True):
            flags = attainable(x, np.asarray(y, dtype=float) - x)
            if len(flags) != len(menu["opts"]) or not flags[np.argmax(y)]:
                raise ValueError("inconsistent legal options")
            byname = defaultdict(list)
            for j, (kind, token) in enumerate(menu["opts"]):
                if kind == 17:
                    byname[vocab[token][1].removesuffix("_CARD")].append(j)
            for name in CARDS[role]:
                ids = byname.get(name)
                if ids:
                    stats[name].update(
                        offers=1,
                        reachable=int(any(flags[i] for i in ids)),
                        chosen=int(np.argmax(y) in ids),
                    )
        for name in CARDS[role]:
            expected = probe["margins"][role]["orbit"][name]
            if (
                stats[name]["offers"] != expected["offers"]
                or stats[name]["chosen"] != expected["full"]
            ):
                raise ValueError("changed audit menu")
        out["roles"][role] = stats
    (ROOT / "envelope.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    audit()
