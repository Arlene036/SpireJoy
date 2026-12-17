"""Relative logit movement at fixed public menus after the rank-four updates."""

import gzip
import json

import numpy as np

from accord_margin import decompose
from duet_fit import SCALE
from duet_probe import policies
from duet_trial import ROOT
from replica_probe import scores
from v5_report import CARDS
from v9_collect import ROLES, digest


def compression(before, after):
    """A diagnostic scale-only fit, centered within each held-out menu."""
    pairs = []
    for p, q in zip(before, after, strict=True):
        a, b = np.asarray(p, float), np.asarray(q, float)
        if a.shape != b.shape or a.ndim != 1 or not np.isfinite([a, b]).all():
            raise ValueError("invalid scores")
        pairs.append((a - a.mean(), b - b.mean()))
    x, y = np.concatenate(pairs, axis=1)
    if x @ x == 0 or y @ y == 0:
        raise ValueError("no alternatives")
    slope = max(0.0, float(x @ y / (x @ x)))
    return {
        "slope": slope,
        "fraction": float(1 - ((y - slope * x) ** 2).sum() / (y @ y)),
    }


def audit():
    import torch

    from v8_fork import TEST, path
    from v8_fork_replay import screens
    from v8_model import read_policy

    torch.set_num_threads(2)
    files = policies()
    p = ROOT / "probe.json"
    probe = json.loads(p.read_text())
    if probe["actors"] != {k: digest(v) for k, v in files.items()}:
        raise ValueError("changed models")
    output = {}
    for role in ROLES:
        rows = []
        for s in TEST:
            f = path("fork", role, s)
            with gzip.open(f) as stream:
                rows.extend(screens(f.with_suffix(".screens.gz"), json.load(stream)))
        rows.sort(key=lambda r: r["n_tok"])
        output[role] = {}
        rates = probe["same"][role]["strata"]["rates"]
        for label in ("rules", "binary"):
            before = "pre_" + label
            x, y = [
                scores(read_policy(files[k])[0].eval(), rows) for k in (before, label)
            ]
            # Halving the scores is part of initialization. Remove this trivial change.
            stats = decompose(role, rows, [SCALE * np.asarray(z) for z in x], y)
            for c in CARDS[role]:
                if any(
                    stats[c][a] != rates[c][b]
                    for a, b in (
                        ("prior", before),
                        ("full", label),
                        ("offers", "offers"),
                    )
                ):
                    raise ValueError("different menu predictions")
            summary = compression([SCALE * np.asarray(z) for z in x], y)
            slope = summary["slope"]
            if slope > 0:
                residual = decompose(
                    role, rows, [slope * SCALE * np.asarray(z) for z in x], y
                )
                for c, d in stats.items():
                    d["residual"] = residual[c].get("lift", 0.0)
                    d["positive_residual"] = residual[c]["positive"]
            output[role][label] = stats
            output[role][label + "_scale"] = summary
    return {"probe": digest(p), "roles": output}


if __name__ == "__main__":
    (ROOT / "margins.json").write_text(
        json.dumps(audit(), indent=2, allow_nan=False) + "\n"
    )
