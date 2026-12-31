"""Diagnostics only. Compare outcome rankings on a withheld continuation stream."""

import json
from pathlib import Path

import numpy as np

from g26_eval import encode
from g65_panel import paired
from g100_fresh import INDEX, load
from g101_eval import file, read
from g101_play import BASE
from v8_collect import digest

HARD = BASE / "hard" / "hold.jsonl"


def leave_out(y):
    """Choose with two streams, score against uniform on the third. Average within root."""
    if (
        y.ndim != 3
        or y.shape[0] != 3
        or y.shape[1] < 2
        or y.shape[2] != 7
        or not (y[:, :, 6] == 1).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid panel")
    outcomes = np.stack((y[:, :, 0], y[:, :, 1], y[:, :, 2], y[:, :, 2:5].mean(-1)), -1)
    scores = np.stack(
        (outcomes[:, :, :2].sum(-1), outcomes[:, :, 2], outcomes[:, :, 3]), -1
    )
    values = []
    for omit, held in enumerate(outcomes):
        average = np.delete(scores, omit, axis=0).mean(0)
        best = average >= average.max(0) - 1e-7
        values.append((best / best.sum(0)).T @ held - held.mean(0))
    return np.mean(values, axis=0)


def panel(data):
    if len(data) != 128 or len({s for s, _ in data}) != 128:
        raise ValueError("partial or repeated panel")
    vals = np.stack([leave_out(y) for _, y in data])
    return {
        "menus": len(data),
        "victories": int(sum(y[:, :, 0].sum() for _, y in data)),
        "ranking": {
            tag: {
                metric: paired(vals[:, a, b])
                for b, metric in enumerate(("won", "joy", "next", "three"))
            }
            for a, tag in enumerate(("terminal", "next", "three"))
        },
    }


def funnel(rows):
    steps = [
        [
            1,
            r["met_boss"],
            r["act1"],
            int(r["exit59"]["cleared"] >= 1),
            r["exit59"]["boss"],
            r["act2"],
            int(r["bosses3"] >= 1),
            r["won"],
        ]
        for r in rows
    ]
    if (np.diff(steps, axis=1) > 0).any():
        raise ValueError("unexpected progression")
    return dict(
        zip(
            ("games", "boss1", "act1", "first2", "boss2", "act2", "boss3", "win"),
            np.sum(steps, axis=0).tolist(),
            strict=True,
        )
    )


def policies():
    from unittest.mock import patch

    import torch

    import g100_bank as bank
    import g101_intervention as test
    from g101_hard import generate

    with patch.object(bank, "FOLDER", HARD.parent):
        order, rows = generate(0)
    tables = HARD.parent / "tables.json"
    ref = json.loads(tables.read_text())
    offset = ref.pop("offsets")
    with patch.multiple(test, INDEX=HARD, jobs=lambda: order, SALTS=(0, 101370)):
        if ref != test.meta() or len(offset) != len(rows) * 4:
            raise ValueError("different combat settings")
    with torch.no_grad():
        d = test.trace(4)
        draft = {}
        combat = {}
        for k in ("fixed", "full", "off", "boost"):
            net = test.actor(k)
            draft[k] = test.probabilities(
                lambda b, e, net=net: test.policy(net, b, e, "split")[0],
                d,
                verify=k == "fixed",
            )
            if k in ("fixed", "full"):
                raw = test.probabilities(net, rows)
                combat[k + "_net"] = raw
                combat[k] = [
                    test.prob(
                        np.log(v.clip(1e-35))
                        + np.asarray(offset[4 * i + 2 * int(k == "full")])
                    )
                    for i, v in enumerate(raw)
                ]
    for tag, group, p, reference in (
        ("draft", d, draft, "intervention"),
        ("battle", rows, combat, "hard"),
    ):
        base = json.loads(Path(f"results/graph101-{reference}.json").read_text())[tag]
        by_hero = {}
        for h in ["Ironclad", "Silent", "both"]:
            ix = [i for i, r in enumerate(group) if h in (r["hero"], "both")]
            part = [group[i] for i in ix]
            dist = {k: [vals[i] for i in ix] for k, vals in p.items()}
            if h != "both" or tag == "battle":
                ref = base[h]["contrasts"] if tag == "battle" else base[h]
                if (
                    test.contrast(part, dist["full"], dist["fixed"])
                    != ref["full-fixed"]
                ):
                    raise ValueError("unexpected contrast")
            uni = [np.ones(r["n_classes"]) / r["n_classes"] for r in part]
            by_hero[h] = {
                k: test.contrast(part, v, uni)["outcomes"] for k, v in dist.items()
            }
        yield tag, by_hero


def main():
    import torch

    torch.set_num_threads(1)
    rows = load()
    draft = [(r["opening"], r["returns"]) for r in rows if r["depth"] == 10]
    hard = []
    for job, sha in map(json.loads, HARD.read_text().splitlines()[1:]):
        p = HARD.parent / f"{job[2]}-1-1.npz"
        if digest(p) != sha:
            raise ValueError("changed lookup")
        with np.load(p, allow_pickle=False) as z:
            hard.append((job[2], z["returns"]))
    keys = ("binary", "warm_control", "practice", "fixed", "full", "cold", "reserve")
    report = {
        "source": digest(Path(__file__)),
        "policies": dict(policies()),
        "data": {k: digest(file(k)) for k in keys},
        "draft_roots": digest(INDEX),
        "battle_roots": digest(HARD),
        "draft": panel(draft),
        "battle": panel(hard),
        "funnel": {k: {h: funnel(v) for h, v in read(k).items()} for k in keys},
    }
    Path("results/graph101-validation.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
