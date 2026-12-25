"""Swap the draft readout and the rest of the build weights on frozen menu contexts."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from g7_probe import network
from g15_probe import augment, choices, complete, contexts, fixed, inputs
from g21_collect import BASE, OUT, write
from g21_credit import geometry, menus
from g21_fit import validate
from g21_probe import STAGE
from g21_run import relation


def hybrids(label, head):
    body, w = network(label)
    body.draft_out.load_state_dict(network(head)[0].draft_out.state_dict())
    return body, w


def scores():
    meta, ix, pairs = contexts()
    original = list(fixed())
    rows = complete(original, ix, pairs, np.stack([x for _, x in meta]))
    opts = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(rows, meta, strict=True)
    ]
    augment(original, ix, meta, opts)
    pair = inputs(meta, opts)
    policies = {"soft": BASE, **STAGE}
    graph = relation("soft")
    z = {}
    for k, name in policies.items():
        if k != "soft" and validate(name) != graph:
            raise ValueError("different graph")
        for kind in [""] if k == "soft" else ["", "head", "body"]:
            body = BASE if kind == "head" else name
            head = BASE if kind == "body" else name
            with patch(
                "g15_probe.network", lambda label, head=head: hybrids(label, head)
            ):
                for suffix, spec in (
                    ("", graph),
                    ("Off", {**graph, "gain": 0.0, "scale": 0.0, "lambda": 0.0}),
                ):
                    scores = choices(pair, k, ["full"], actors={k: body}, relation=spec)
                    z[kind + k + suffix] = np.stack(scores["full"][: len(original)])
    return z


def contrast(z, k, suffix):
    def delta(label):
        d = (z[label + suffix] - z["soft" + suffix]).astype(np.float64)
        return d - d.mean(1, keepdims=True)

    a = delta(k)
    b = delta("head" + k)
    c = delta("body" + k)
    n = float(np.sum(a * a))
    if n <= 0:
        raise ValueError("unchanged run")
    win = z[k + suffix].argmax(1)
    return {
        "head_parallel": float((a * b).sum() / n),
        "body_parallel": float((a * c).sum() / n),
        "remainder_parallel": float((a * (a - b - c)).sum() / n),
        "head_diff": int(sum(z["head" + k + suffix].argmax(1) != win)),
        "body_diff": int(sum(z["body" + k + suffix].argmax(1) != win)),
        "head_and_body_cos": geometry(b, c)["cosine"],
    }


def report(z):
    data = {}
    for suffix in ("", "Off"):
        row = data["off" if suffix else "on"] = {}
        for kind in ("", "head", "body"):
            t = {k + suffix: z[kind + k + suffix] for k in STAGE}
            t["soft" + suffix] = z["soft" + suffix]
            row[kind or "complete"] = menus(t, suffix)
        for k in STAGE:
            row[k] = contrast(z, k, suffix)
    return data


def main():
    import torch

    torch.set_num_threads(2)
    z = scores()
    folder = OUT / "stage"
    folder.mkdir(exist_ok=True, parents=True)
    stage = folder / "fixed.npz"
    if stage.exists():
        with np.load(stage) as current:
            for k in ("soft", *STAGE):
                for suffix in ("", "Off"):
                    np.testing.assert_array_equal(current[k + suffix], z[k + suffix])
    else:
        np.savez_compressed(stage, **z)
    res = report(z)
    write(Path("results/graph21-decompose.json"), res)
    for mode, d in res.items():
        print(mode, d["first"], d["head"]["joy_base_diff"], d["body"]["joy_base_diff"])


if __name__ == "__main__":
    main()
