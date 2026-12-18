"""Held-stream checks on the fit menus and a separate development screen set."""

import json
from collections import Counter
from itertools import islice

import numpy as np

from chord_extend import CHECK, ROOT, more
from chord_fit import LABELS, validate
from chord_loss import batch, projected
from chord_trial import POLICIES, weights
from junction_data import CHECK as FIRST_CHECK
from junction_data import load
from junction_diagnostics import choice, fixed, page
from junction_export import breakdown, stretch
from junction_loss import relative_bce
from junction_switch import inputs as screening_paths
from relay_cache import model_for, paths
from v9_collect import digest
from v9_data import decode


def predict(rows, tags):
    import torch

    from replica_probe import scores
    from v8_model import read_policy

    torch.set_num_threads(2)
    return {tag: scores(read_policy(weights(tag)[-1])[0].eval(), rows) for tag in tags}


def reliability(boards):
    """One vote per pair and withheld stream. Restrict to two winning outcomes."""
    stats = Counter()
    for train, test in boards:
        a, b = map(np.asarray, (train, test))
        i, j = np.triu_indices(a.shape[1], 1)
        mask = (a[:, i, 0] * a[:, j, 0]) > 0
        d = ((a[:, i, 1] - a[:, j, 1]) * mask).sum(axis=0)
        hold = (b[:, i, 0] * b[:, j, 0]) > 0
        out = b[:, i, 1] - b[:, j, 1]
        # No weight for a failure, a tied prediction or tied reference.
        usable = hold & (d != 0) & (out != 0)
        stats.update(
            menus=1,
            pairs=int(usable.sum()),
            correct=int(((d * out > 0) & usable).sum()),
            train=a.shape[0] * len(i),
            check=b.shape[0] * len(i),
        )
    return dict(stats)


def reserved():
    data, held = load(), load(check=True)
    new, test = more(data), more(data, held=True)
    rows, boards, expanded = [], [], []
    early, late = [], []
    for m, t in zip(data, held, strict=True):
        key = m["key"]
        first, fourth = m.pop("outcomes"), t.pop("outcomes")
        if m != t:
            raise ValueError("wrong observation")
        role, seed = key.split("-")
        log = paths("binary", role, int(seed))[0][1]
        row = next(islice(decode(log), m["idx"], None))
        if row["dtype"] != 10 or row["index"] != m["idx"] or row["n_classes"] != m["n"]:
            raise ValueError("wrong menu")
        if key in new:
            expanded.append(len(rows))
            early.append((first, test[key]))
            late.append((first + new[key], test[key]))
        boards.append(
            (
                np.asarray(first + new.get(key, [])),
                np.asarray(fourth + test.get(key, [])),
            )
        )
        rows.append(row)
    preds = predict(rows, ("parent", *POLICIES))
    summary = {
        "reserved": [digest(x) for x in (FIRST_CHECK, CHECK)],
        "fit_endings": sum(a.shape[0] * a.shape[1] for a, _ in boards),
        "held_endings": sum(b.shape[0] * b.shape[1] for _, b in boards),
        "before": reliability(early),
        "after": reliability(late),
        "all": reliability(boards),
        "policy_means": {k: choice(v, boards) for k, v in preds.items()},
        "expanded_policy_means": {
            k: choice([v[i] for i in expanded], [boards[i] for i in expanded])
            for k, v in preds.items()
        },
    }
    return preds, summary


def audit(predictions):
    import torch

    from loom_net import forward

    b, y = batch()
    z0 = b["z"]
    legal = b["legal"]

    def padded(tag):
        v = z0.clone()
        for j, a in enumerate(predictions[tag]):
            if int(legal[j].sum()) != len(a):
                raise ValueError("mismatched logits")
            v[j, : len(a)] = torch.tensor(a) / 2.5
        return v

    error = float(abs(padded("parent") - z0).max())
    if error > 0.003:
        raise ValueError("changed initial policy")
    out = {"reference_error": error}
    screens = [x[-1] for x in screening_paths()]
    common = predict(screens, ["parent", "junction", *LABELS])
    width = max(len(z) for z in common["parent"])
    valid = np.array([[j < len(z) for j in range(width)] for z in common["parent"]])

    def aligned(tag):
        return np.array([list(z) + [0.0] * (width - len(z)) for z in common[tag]])

    for col, k in enumerate(LABELS):
        meta = validate(k)
        model = model_for("binary")
        model.load_state_dict(
            torch.load(ROOT / k / "joint.pt", weights_only=True)["model"]
        )
        with torch.inference_mode():
            z = forward(model, b)[0]
        current = padded(k)
        err = float(abs(current - z).max())
        value = float(relative_bce(projected(current, z0, legal), legal, y[:, col]))
        if err > 0.003 or abs(value - meta["final"]["comparison"]) > 1e-5:
            raise ValueError("exported policy mismatch")

        def analyze(tag, col=col):
            raw = padded(tag)
            return {
                **breakdown(z0.numpy(), raw.numpy(), y[:, col].numpy(), legal.numpy()),
                "stretch": stretch(z0.numpy(), raw.numpy(), legal.numpy()),
            }

        previous = "victory" if col == 0 else "junction"
        out[k] = {
            "actor": meta["actors"][-1],
            "error": err,
            "loss": value,
            **analyze(k),
            "on_same_targets": {p: analyze(p) for p in (previous, LABELS[1 - col])},
            "development": {
                "menus": len(screens),
                "changed": sum(
                    int(np.argmax(a) != np.argmax(c))
                    for a, c in zip(common["parent"], common[k], strict=True)
                ),
                **stretch(aligned("parent"), aligned(k), valid),
            },
        }
    return out


def extra(rows):
    t = predict(rows, LABELS)
    return {"control": t["binary"], "chord": t["chord"]}


if __name__ == "__main__":
    preds, stream = reserved()
    exports = audit(preds)
    tables, examples = fixed(other=extra)
    page(
        examples,
        root=ROOT,
        extra={"chord": "Chord", "control": "纯胜负 · 校准"},
        title="CHORD",
        fixed_only=True,
    )
    for filename, d in [
        ("exports", exports),
        (
            "audit",
            {
                "actors": {k: digest(weights(k)[-1]) for k in POLICIES},
                "streams": stream,
                "fixed_endings": tables,
            },
        ),
    ]:
        (ROOT / (filename + ".json")).write_text(
            json.dumps(d, indent=2, allow_nan=False) + "\n"
        )
    print(len(examples), "menus", stream["all"])
