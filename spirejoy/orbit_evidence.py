"""Descriptive audit of the expanded fork archive. Never imported by the reward."""

import json
from collections import Counter, defaultdict

import numpy as np

from accord_review import menus
from effect_rules import load_vocab
from orbit_trial import POLICIES, ROOT, actors
from pulse_reward import Pulse
from replica_probe import public, scores
from reprise_expand import OPENINGS, coverage
from v5_report import CARDS
from v9_collect import ROLES, digest


def tier(count):
    if count < 2:
        return str(count)
    return "2-4" if count < 5 else "5+"


def observe(role, rows, logits, known, vocab):
    """One common sampled suffix per action. Never score skip as a new card."""
    cut = Pulse(role).reference["cut"]
    total = Counter()
    types = defaultdict(Counter)
    matches = defaultdict(Counter)
    policy = defaultdict(Counter)
    for i, (_, _, _, _, grid, opts) in enumerate(rows):
        if grid.shape != (1, len(opts), 3) or len(opts) <= 1:
            raise ValueError("expected a single stream on all legal alternatives")
        win, s, j = grid[0].T
        high = (win > 0) & (s >= cut)
        utility = 0.2 * win + 0.8 * j
        total.update(
            menus=1,
            options=len(opts),
            any_win=int(win.any()),
            multi_win=int(win.sum() >= 2),
            all_win=int(win.all()),
            high_and_ordinary=int(0 < high.sum() < win.sum()),
        )
        picks = {}
        for label, batch in logits.items():
            if len(batch) != len(rows) or len(batch[i]) != len(opts):
                raise ValueError("misaligned alternatives")
            idx = int(np.argmax(batch[i]))
            picks[label] = idx
            policy[label].update(
                wins=int(win[idx]),
                high=int(high[idx]),
                reward_sum=float(utility[idx]),
                skip=int(opts[idx][0] == 18),
            )
        policy["uniform"].update(
            wins=float(win.mean()),
            high=float(high.mean()),
            reward_sum=float(utility.mean()),
        )
        for idx, (kind, token) in enumerate(opts):
            if kind == 18:
                continue
            if kind != 17:
                raise ValueError("unexpected option")
            name = vocab[token][1].removesuffix("_CARD")
            groups = [types[tier(len(known.get(token, ())))]]
            if name in CARDS[role]:
                groups.append(matches[name])
            for group in groups:
                group.update(
                    offers=1,
                    wins=int(win[idx]),
                    high=int(high[idx]),
                    unique_best=int(utility[idx] > np.delete(utility, idx).max()),
                    **{k: int(a == idx) for k, a in picks.items()},
                )
    return {
        "total": total,
        "prior_exposure": types,
        "observed_only": matches,
        "actors": policy,
    }


def record(keys, base, pooled, guards, info):
    from orbit_fit import validated
    from v8_model import read_policy

    models = {k: actors(k)[-1] for k in POLICIES}
    report = {"training": {"orbit": validated()}}
    screens = menus(report, (keys, base, pooled, guards, info), label="orbit")
    (ROOT / "screens.json").write_text(
        json.dumps(screens, ensure_ascii=False, allow_nan=False)
    )
    result = {
        "sample_sha256": info["sample_sha256"],
        "screens": digest(ROOT / "screens.json"),
        "actors": {k: digest(p) for k, p in models.items()},
        "roles": {},
    }
    known = coverage()
    vocab = load_vocab()
    for role in ROLES:
        rows = [
            m
            for (p, _), m in zip(keys, pooled, strict=True)
            if m[0] == role and int(p.stem.split("-")[1]) in OPENINGS
        ]
        inputs = [public(m[3]) for m in rows]
        logits = {
            k: scores(read_policy(p)[0].eval(), inputs) for k, p in models.items()
        }
        result["roles"][role] = observe(role, rows, logits, known[role], vocab)
    if any(
        sum(x["total"][k] for x in result["roles"].values()) != v
        for k, v in info["added"].items()
    ):
        raise ValueError("lost new menus")
    (ROOT / "evidence.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    import torch

    from orbit_fit import training

    torch.set_num_threads(2)
    record(*training()[1:])
