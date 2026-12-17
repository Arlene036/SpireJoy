"""One natural trajectory per opening. All observed candidate IDs get fork evidence."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from cover_trial import evaluator
from coverage_fill import ROOT as FILL
from coverage_fill import plan, verify
from curve_fresh import FRESH, actors, folder
from pulse_fit import ARMS, EPOCHS, LR, SEED, STARTS, batch, train
from pulse_reward import REFERENCE, Pulse
from pulse_schedule import SELECTED
from v9_collect import PARENT, ROLES, collect, digest, weights
from v9_data import load_parent

ROOT = Path("runs/balance")


def join_trials(trials):
    """Append only continuations. Roots keep their original natural row indices."""
    h, rows, episodes, grids = next(trials)
    base_end = episodes[0][1]
    states = [h]
    end = len(h)
    for h2, r2, eps, extra in trials:
        if eps[0] != episodes[0] or not np.array_equal(h2[:base_end], h[:base_end]):
            raise ValueError("different natural paths")
        if grids.keys() & extra.keys():
            raise ValueError("duplicate menu for an opening")
        for i in extra:
            if i >= base_end or r2[i]["is_combat"]:
                raise ValueError("wrong extra root")
            if i in rows:
                if not np.array_equal(rows[i]["logits"], r2[i]["logits"]):
                    raise ValueError("inconsistent root")
            else:
                # An additional forced record is for comparison only.
                rows[i] = dict(r2[i], sample=False)
        shift = end - base_end
        for i, r in r2.items():
            if i >= base_end:
                rows[i + shift] = dict(r, index=i + shift)
        states.append(h2[base_end:])
        grids.update(extra)
        for start, stop, w, j, idx in eps[1:]:
            if start + shift != end or idx not in extra:
                raise ValueError("invalid continuation boundary")
            episodes.append((start + shift, stop + shift, w, j, idx))
            end = stop + shift
        if end != len(h2) + shift:
            raise ValueError("unaccounted states")
    if not grids:
        raise ValueError("missing fork evidence")
    return (np.concatenate(states) if len(states) > 1 else h, rows, episodes, grids)


def rebalance(menus):
    """Within each character split mass across openings, then across menus."""
    n = Counter((role, r["opening"]) for role, r, _ in menus)
    totals = Counter(role for role, _ in n)
    if set(totals) != set(ROLES) or len(set(totals.values())) != 1:
        raise ValueError("unequal parent counts")
    return [
        (k, dict(row, menu_mass=1 / (totals[k] * n[k, row["opening"]])), grid)
        for k, row, grid in menus
    ]


def prepared(model, n, *, sweep, scorer):
    if n != len(STARTS) or sweep != SELECTED or scorer is not Pulse:
        raise ValueError("unexpected trial")
    check = verify()
    additions = defaultdict(list)
    for i, roots in enumerate(plan()[0]):
        for key in roots:
            additions[key].append(FILL / str(i) / (key + ".gz"))
    files = sha256()

    def loader(task, table, *, taste, sweep):
        role, start, file = task
        sources = [file, *additions.get(file.stem, [])]
        if len(sources) > 1 and not sweep:
            raise ValueError("extra trial outside the sweep")

        def trials():
            for src in sources:
                for f in [src, src.with_suffix(".bin"), src.with_suffix(".bin.h")]:
                    files.update(bytes.fromhex(digest(f)))
                yield load_parent((role, start, src), table, taste=taste, sweep=sweep)

        arrays, rows, episodes, grids = join_trials(trials())
        for i in grids:
            rows[i] = dict(rows[i], opening=start)
        return arrays, rows, episodes, grids

    groups, menus, info = batch(model, n, sweep=sweep, scorer=scorer, loader=loader)
    menus = rebalance(menus)
    sizes = Counter((k, r["opening"]) for k, r, _ in menus)
    if (
        len(sizes) != 80
        or len(menus) != 167
        or sum(y.shape[1] for _, _, y in menus) != 671
    ):
        raise ValueError("incomplete training set")
    # Fingerprint the sampled PPO decisions independently of the reward.
    draws = sha256()
    for key in sorted(groups):
        if len(groups[key]) != 480:
            raise ValueError("unbalanced PPO group")
        for r in groups[key]:
            draws.update(r["h"].tobytes())
            draws.update(bytes([r["a"]]))
    info.update(
        fill=check,
        source_sha256=files.hexdigest(),
        draws_sha256=draws.hexdigest(),
        menu_count_histogram=sorted(Counter(sizes.values()).items()),
    )
    return groups, menus, info


def validate(arm):
    folder = ROOT / arm
    d = json.loads((folder / "summary.json").read_text())
    if (
        d["arm"] != arm
        or d["alpha"] != ARMS[arm]
        or d["scorer"] != "Pulse"
        or d["smoke"]
        or d["seed"] != SEED
        or d["lr"] != LR
        or d["reference"] != digest(REFERENCE)
        or d["actors"] != [digest(f) for f in weights(folder)]
        or d["training"]["original"][1:] != [digest(f) for f in weights(PARENT)]
        or len(d["epochs"]) != EPOCHS
    ):
        raise ValueError("unexpected policy")
    return d


def fit():
    train(sweep=SELECTED, root=ROOT, version="balanced-fill", prepare_data=prepared)
    if validate("pulse")["training"] != validate("win")["training"]:
        raise ValueError("mismatched data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "controls", *ARMS])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "train":
        fit()
    elif args.mode == "controls":
        for name, files in actors("cover").items():
            if name in ("instinct", *ARMS):
                collect(
                    folder("cover", name),
                    files,
                    FRESH,
                    "eval",
                    args.jobs,
                    actor=evaluator(),
                )
    else:
        validate(args.mode)
        collect(
            ROOT / ("eval-" + args.mode),
            weights(ROOT / args.mode),
            FRESH,
            "eval",
            args.jobs,
            actor=evaluator(),
        )
