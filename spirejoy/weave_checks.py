"""Separate passive post-fit checks. Never give names, fork outcomes or menu diagnostics to PPO."""

import argparse
import json
from collections import Counter

from pulse_reward import Pulse
from v9_collect import ROLES, digest, read
from weave_capture import ROOT
from weave_forks import SAMPLE, folder, identity, verify
from weave_trial import verify as panel
from weave_trial import weights


def tally(games, rule):
    p = verify(games)
    result = Counter(starts=1)
    if p is None:
        return result
    g, *arms = games
    _, _, opts, chosen, _ = p
    (skip,) = [i for i, (kind, _) in enumerate(opts) if kind == 18]
    w = [int(b["won"]) for b in arms]
    h = [int(rule.target(b) >= rule.reference["cut"]) for b in arms]
    if not all(y <= x for x, y in zip(w, h, strict=True)):
        raise ValueError("high score on a loss")
    if w[chosen] != g["won"] or h[chosen] != (rule.target(g) >= rule.reference["cut"]):
        raise ValueError("different assessment")
    result.update(
        menus=1,
        options=len(opts),
        multiple_wins=int(sum(w) >= 2),
        all_win=int(all(w)),
        high_varies=int(any(h) and sum(h) < sum(w)),
        win=sum(w),
        high=sum(h),
        natural_win=w[chosen],
        natural_high=h[chosen],
    )
    # Once all options win, the binary target cannot distinguish any of them.
    # Restrict the comparison to menus with a strict difference in the proxy.
    mixed = all(w) and 0 < sum(h) < len(w)
    result.update(
        safe_mixed=int(mixed),
        safe_selected_high=int(mixed) * h[chosen],
        safe_skip_high=int(mixed) * h[skip],
        safe_random_expected=int(mixed) * sum(h) / len(h),
        missed_high=int(any(h) and not h[chosen]),
        missed_high_on_win=int(any(h) and not h[chosen] and w[chosen]),
    )
    if skip == chosen:
        result.update(
            skipped=1,
            skipped_win=w[skip],
            skipped_high=h[skip],
            skipped_other_high=int(any(x for i, x in enumerate(h) if i != skip)),
        )
    else:
        result.update(
            picked=1,
            picked_win=w[chosen],
            picked_high=h[chosen],
            instead_win=w[skip],
            instead_high=h[skip],
            both_win=w[skip] * w[chosen],
            lost_win=w[chosen] * (1 - w[skip]),
            gained_win=w[skip] * (1 - w[chosen]),
            lost_high=h[chosen] * (1 - h[skip]),
            gained_high=h[skip] * (1 - h[chosen]),
        )
    return result


def forks(tag):
    dest = folder(tag)
    source, files = panel(tag)
    if identity(files) != json.loads((dest / "config.json").read_text()):
        raise ValueError("fork actor mismatch")
    table = {}
    for role in ROLES:
        rule = Pulse(role)
        total = Counter()
        for s in SAMPLE:
            name = f"{role}-{s}.gz"
            (g,) = read(source / name)
            games = read(dest / name)
            if g != games[0]:
                raise ValueError("different ordinary game")
            total.update(tally(games, rule))
        table[role] = dict(total)
    return table


def context(tag, *, get_weights=weights):
    import torch

    from relay_context import compare, sample
    from replica_probe import scores
    from v8_model import read_policy

    torch.set_num_threads(2)
    rows, keys, info = sample()
    actor = get_weights(tag)[-1]
    observed = compare(scores(read_policy(actor)[0].eval(), rows), keys)
    return {
        "actor": digest(actor),
        "order": ["sparse", "dense"],
        "panel": info,
        "observed": observed,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["context", "forks"])
    cli.add_argument("tag", choices=["binary", "weave"])
    args = cli.parse_args()
    data = (context if args.mode == "context" else forks)(args.tag)
    (ROOT / f"{args.mode}-{args.tag}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    print(args.mode, args.tag, data, flush=True)
