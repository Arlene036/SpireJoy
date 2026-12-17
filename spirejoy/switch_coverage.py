"""Count the information available to each training objective, after fitting.

Named diagnostics do not feed the learner. PPO screens are reconstructed in the
same order as the sample manifest, accounting for sampling with replacement.
"""

from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np

from effect_rules import load_vocab
from switch_collect import ROOT, TRAIN
from switch_fit import BUDGET, SEED
from v5_report import CARDS
from v9_collect import ROLES, read
from v9_data import decode, sample, strata


def coverage(expected_sha):
    totals = {k: defaultdict(Counter) for k in ROLES}
    v = load_vocab()
    fingerprint = sha256()
    rng = np.random.default_rng(SEED)
    for s in TRAIN:
        for role in ROLES:
            path = ROOT / "train" / f"{role}-{s}.gz"
            main, *runs = read(path)
            parent = {r["fork"][0] for r in runs}
            eps = [
                (r["start"], r["end"], None, None, r["fork"][0] if j else None)
                for j, r in enumerate([main, *runs])
            ]
            rows = {r["index"]: r for r in decode(path.with_suffix(".bin"))}
            h = np.memmap(
                path.with_suffix(".bin.h"),
                dtype=[("tower", "<u4"), ("h", "<f4", 256)],
                mode="r",
            )
            groups = strata(eps, rows)
            picks = {
                i: (options, chosen)
                for g in runs
                for _, _, options, chosen, i in g["picks"]
            }
            counts = totals[role]

            def record(label, opts, pick=None, counts=counts):
                opts = {
                    i: v[o][1].removesuffix("_CARD")
                    for i, (k, o) in enumerate(opts)
                    if k == 17
                }
                counts[label].update(set(opts.values()))
                if pick in opts:
                    counts[label + "_taken"][opts[pick]] += 1

            for _, _, opts, _, i in main["picks"]:
                record("prefix", opts)
                if i in parent:
                    record("fork", opts)
            for opts, pick in picks.values():
                record("suffix", opts, pick)
            for t in (False, True):
                for i in sample(groups[t, True], BUDGET, rng):
                    row = rows[i]
                    fingerprint.update(row["logits"].tobytes())
                    fingerprint.update(h["h"][i].tobytes())
                    fingerprint.update(bytes([row["a"]]))
                    if row["dtype"] == 10 and row["n_classes"] > 1:
                        opts, pick = picks[i]
                        if row["a"] != pick:
                            raise ValueError("incorrect offer")
                        record("ppo", opts, pick)
    if expected_sha != fingerprint.hexdigest():
        raise ValueError("different PPO samples")
    return {
        k: {
            "distinct": {field: len(x) for field, x in counts.items()},
            "observed_only": {
                card: {field: x[card] for field, x in counts.items()}
                for card in CARDS[k]
            },
        }
        for k, counts in totals.items()
    }


def extension():
    """Verify the extra archived rollouts separately from the fitted samples."""
    import json

    from switch_collect import SOURCE, files
    from switch_expand import schedule
    from v9_collect import ACTOR, digest

    todo, data = schedule()
    vocab = load_vocab()
    h = [digest(ACTOR), *map(digest, files())]
    cnt = {role: defaultdict(Counter) for role in ROLES}
    for j, roots in enumerate(todo):
        path = ROOT / "extra" / str(j)
        if (
            json.loads((path / "config.json").read_text()) != ["sweep", *h, list(TRAIN)]
            or json.loads((path / "roots.json").read_text()) != roots
        ):
            raise ValueError("different extension")
        for key, i in roots.items():
            g, *runs = read(path / f"{key}.gz")
            if g != read(SOURCE / f"{key}.gz")[0]:
                raise ValueError("changed natural path")
            role = key.split("-")[0]
            act, _, opts, _, _ = next(r for r in g["picks"] if r[-1] == i)
            if [r["fork"] for r in runs] != [
                [i, act, 0, a, len(opts)] for a in range(len(opts))
            ]:
                raise ValueError("not every action was covered")
            for (kind, token), r in zip(opts, runs, strict=True):
                if kind != 17:
                    continue
                name = vocab[token][1].removesuffix("_CARD")
                cnt[role][name].update(trials=1, wins=int(r["won"]))
    for role in ROLES:
        data[role]["observed_only"] = {k: dict(cnt[role][k]) for k in CARDS[role]}
    return data
