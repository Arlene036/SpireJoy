"""Audit live PPO probabilities and graph-on/off comparisons with immutable decision panels."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g91_audit as choices
import g94_audit as ranking
import g103_audit as sampling
import g104_audit as panel
from g26_eval import HEROES, encode
from g89_audit import panel as offers
from g98_audit import repaired
from g116_eval import ARMS, CELLS, COST, FACTORS, KEYS, SWAPS, folder, settings, stamp
from v8_collect import digest


def actor(k, step=None):
    if step not in (None, 152, 176):
        raise ValueError(step)
    return panel.actor("parent" if step == 152 else k)


def bootstrap(gaps, n, masses):
    """Resample complete menus, keeping overlap between all score pairs."""
    pos = (gaps > 1e-5).all(1)
    neg = (gaps < -1e-5).all(1)
    i, j = np.where(pos[:, None] & neg[None, :] & (n[:, None] == n[None, :]))
    if not len(i):
        raise ValueError("no stable pairs")
    scores = {}
    for k, p in masses.items():
        gap = p[i] - p[j]
        scores[k] = (gap > 1e-7).astype(float) + 0.5 * (abs(gap) <= 1e-7)
    rng = np.random.default_rng(116580)
    count = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=3000)
    freq = count[:, i] * count[:, j]
    freq = freq[freq.sum(1) > 0]
    weights = freq / freq.sum(1, keepdims=True)

    def ci(obs, values):
        return [float(obs), *np.quantile(values, [0.025, 0.975]).tolist()]

    out = {}
    for k, v in scores.items():
        d = v - scores["control"]
        out[k] = {
            "auc": ci(v.mean(), weights @ v),
            "difference": ci(d.mean(), weights @ d),
        }
    return {
        "valid": len(freq),
        "positive": int(pos.sum()),
        "negative": int(neg.sum()),
        "actors": out,
    }


def boot(rows, expected):
    gaps = np.array([choices.signs(m) for m, _ in rows])
    n = np.array([r["n_classes"] for _, r in rows])
    masses = {
        k: np.array(
            [
                v[~np.asarray(m["take"], bool)].sum()
                for v, (m, _) in zip(
                    choices.predict(panel.actor(k), rows), rows, strict=True
                )
            ]
        )
        for k in (*CELLS, "parent", "noorder")
    }
    report = bootstrap(gaps, n, masses)
    if any(
        abs(d["auc"][0] - expected[k]["stop"]["auc"]) > 1e-9
        for k, d in report["actors"].items()
    ):
        raise ValueError("different diagnostic labels")
    return report


def main(n):
    torch.set_num_threads(1)
    out = {
        "source": digest(Path(__file__)),
        "heroes": {},
        "dependencies": {
            p: digest(Path(p))
            for p in (
                "g104_audit.py",
                "g103_audit.py",
                "g103_probe.py",
                "g98_audit.py",
                "g91_audit.py",
                "g94_audit.py",
                "g89_audit.py",
                "results/graph89-panel.json",
                "g69_policy.py",
                "g102_bank.py",
                "g101_intervention.py",
            )
        },
    }
    with (
        torch.no_grad(),
        patch.multiple(panel, ARMS=ARMS, CELLS=CELLS, FACTORS=FACTORS, folder=folder),
        patch.multiple(
            sampling,
            actor=panel.actor,
            ARMS=ARMS,
            settings=settings,
            stamp=stamp,
            COLD=COST,
            SWAPS=SWAPS,
            corrected=lambda k: ARMS[k].arm in (*CELLS, "noorder", "parent"),
        ),
        patch.multiple(choices, actor=panel.actor, KEYS=KEYS),
        patch.object(ranking, "actor", actor),
    ):
        out["parity"] = {k: sampling.validate(k) for k in ARMS}
        print("parity OK", flush=True)
        for h in HEROES:
            rows = offers(h)
            fixed = [(m, repaired(r)) for m, r in rows]
            draft = choices.draft(rows)
            draft["actors"].pop("base")
            draft["actors"].update(
                {
                    k: v
                    for k, v in choices.draft(fixed)["actors"].items()
                    if k in (*CELLS, "noorder", "parent", "off", "boost")
                }
            )
            out["heroes"][h] = {
                "draft": draft,
                "reliability": boot(fixed, draft["actors"]),
                "skip": panel.skip(fixed),
                "tracking": {
                    k: ranking.tracking(fixed, k, steps=(152, 176)) for k in CELLS
                },
            }
    print("draft OK", flush=True)
    # The fixed reference actor for combat probes must use its original checkpoint.
    with (
        torch.no_grad(),
        patch.multiple(panel, ARMS=ARMS, CELLS=CELLS, FACTORS=FACTORS, folder=folder),
    ):
        out["combat"] = panel.combat(n)
    Path("results/graph116-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
