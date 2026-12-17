"""Action exposure, and tests of whether a fourth resimulation agrees with three."""

import json
from collections import Counter
from functools import partial

import numpy as np

from cascade_fit import validated
from cascade_probe import policies
from cascade_reward import Cascade
from cascade_trial import ROOT, actors
from compass_data import dataset
from compass_fit import check_pairs
from replica_probe import BLOCKS, checked_predictions
from tempo_audit import audit
from tempo_reward import Tempo
from tempo_trial import actors as parent
from v9_collect import ROLES, read
from v9_data import load_parent


def agreement(y):
    """Split within one opening. Do not select among tied options by menu order."""
    if y.ndim != 2 or y.shape[0] != 4 or not np.isfinite(y).all():
        raise ValueError("need four matched continuation draws")
    out = Counter()
    for j, trial in enumerate(y):
        keep = np.delete(y, j, axis=0)
        chosen = keep.mean(0)
        best = chosen == chosen.max()
        out.update(
            folds=1,
            uniform=float(trial.mean()),
            naive=float(trial[best].mean()),
            discovery=float(chosen.max() - chosen.mean()),
            unique=int(best.sum() == 1),
        )
        # Compare each strict 3-stream ordering to the remaining stream.
        a, b = np.where(chosen[:, None] > chosen[None, :])
        out.update(
            strict=len(a),
            concordant=int(np.sum(trial[a] > trial[b])),
            discordant=int(np.sum(trial[a] < trial[b])),
        )
    return out


def equal_wins(y):
    """Check payoff ordering only for options that won on every matched draw.

    This intentionally conditions on observed outcomes, so it is descriptive
    and cannot be used as a deployment selector or an unconditional estimate.
    """
    if y.ndim != 2 or len(y) != 4 or not np.isfinite(y).all():
        raise ValueError("invalid payoff matrix")
    good = y[:, np.all(y > 0, axis=0)]
    out = Counter(eligible=int(good.shape[1] >= 2))
    if good.shape[1] < 2:
        return out
    for j, trial in enumerate(good):
        discovery = np.delete(good, j, axis=0)
        mean = discovery.mean(0)
        i, k = np.where(mean[:, None] > mean[None, :])
        stable = np.all(discovery[:, i] > discovery[:, k], axis=0)
        for tag, mask in (("all", np.ones(len(i), bool)), ("stable", stable)):
            v = trial[i[mask]] - trial[k[mask]]
            out[tag + "_right"] += int((v > 0).sum())
            out[tag + "_wrong"] += int((v < 0).sum())
            out[tag + "_ties"] += int((v == 0).sum())
            out[tag + "_advantage"] += float(v.sum())
    return out


def reliability():
    files = policies()
    book = {
        k: {key: Counter() for key in ("win", "pulse", "compass", "cascade")}
        for k in ROLES
    }
    rules = {k: (Tempo(k), Cascade(k)) for k in ROLES}
    for j in range(len(BLOCKS)):
        tasks, answers = checked_predictions(j, files, answer_root=ROOT)
        for role, start, path in tasks:
            baseline, cascade = rules[role]
            _, rows, _, grids = load_parent(
                (role, start, path), None, taste=cascade.base
            )
            scores = {i: np.full((*g.shape[:2], 4), np.nan) for i, g in grids.items()}
            for g in read(path)[1:]:
                i, _, rep, a, _ = g["fork"]
                w, s = grids[i][rep, a]
                scores[i][rep, a] = [w, s, baseline.target(g), cascade.target(g)]
            for i, y in scores.items():
                key = f"{path.stem}-{i}"
                if not np.allclose(
                    answers["parent"][key], rows[i]["logits"], atol=0.003, rtol=0
                ):
                    raise ValueError("unmatched evaluation screen")
                for c, (name, total) in enumerate(book[role].items()):
                    reward = (
                        y[:, :, 0]
                        if name == "win"
                        else 0.2 * y[:, :, 0] + 0.8 * y[:, :, c]
                    )
                    total.update(agreement(reward))
                    total.update(equal_wins(reward))
                    for alias in files:
                        ix = int(np.argmax(answers[alias][key]))
                        total[alias] += float(reward[:, ix].sum())
    return book


def run():
    new = validated()
    trained = {"win": check_pairs()["win"], "cascade": new}
    report = audit(
        data=partial(dataset, scorer=Cascade),
        trained=trained,
        objectives={"win": "win", "cascade": "cascade"},
        files=lambda name: parent("start") if name == "start" else actors(name),
    )
    report["hashes"] = {k: m["actors"][2] for k, m in trained.items()}
    report["reliability"] = reliability()
    (ROOT / "evidence.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
