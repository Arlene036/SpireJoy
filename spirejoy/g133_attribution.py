"""Where did the supported long-tail target go? An independent decision audit."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import g131_fork as bank
import g133_confirm as check
import g133_play as play
import g133_train as fit
from g26_eval import encode
from g65_panel import paired
from g76_train import read_net
from g128_train import logits, unpack
from g129_objective import distribution
from v8_collect import digest

KINDS = {"play": (1, 2), "end": (3,), "potion": (4, 5), "other": (6, 7, 8)}
ACTORS = ("guard", "branch", "anchor", "limit", "aligned")


def detail(kinds, p, goal, q, prior, prob):
    kinds = np.array(kinds)
    rare = p < 0.001
    up = np.maximum(goal - p, 0) * rare
    effect = q - p @ q
    fit = prior - p @ prior
    if not np.isin(kinds, sum(KINDS.values(), ())).all():
        raise ValueError("unknown action")
    row = {}
    for name, labels in KINDS.items():
        ix = np.isin(kinds, labels)
        row[name + "/mass"] = float(up[ix].sum())
        row[name + "/held"] = float(up[ix] @ effect[ix])
        row[name + "/fit"] = float(up[ix] @ fit[ix])
        row[name + "/menus"] = float(up[ix].sum() > 0.01)
    for k, a in prob.items():
        row[k + "/held"] = float((a - p) @ effect)
        row[k + "/fit"] = float((a - p) @ fit)
        row[k + "/retained"] = float(np.minimum(up, np.maximum(a - p, 0)).sum())
        row[k + "/top"] = int(a.argmax() != p.argmax())
    return row


def results(rows, group, scale, checkpoints):
    args, _, mask = unpack([r["case"] for r in rows])
    prob = {
        k: logits(v, *args, True).masked_fill(mask, -1e7).double().softmax(1).numpy()
        for k, v in checkpoints.items()
    }
    for i, r in enumerate(rows):
        h, s = r["hero"], r["opening"]
        data = group[(h, s)]
        if data["caps"]:
            continue
        baseline = r["prob"] / sum(r["prob"])
        forecast = fit.old.select(r["q"], s)[1][..., 1]
        y = distribution(forecast, baseline, scale)[1]
        fresh = np.asarray(data["rows"])[..., 3:6].mean(0) @ np.array([0.3, 0.4, 0.3])
        a = {k: v[i, : len(baseline)] for k, v in prob.items()}
        if not np.allclose(a.pop("fixed"), baseline, atol=5e-5):
            raise ValueError("wrong baseline action probabilities")
        yield detail(r["cls_kind"], baseline, y, fresh, forecast.mean(0), a)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    source = Path("results/graph133-confirm.json")
    summary = json.loads(source.read_text())
    models = {k: play.folder(play.ARMS[k]) for k in ("fixed", *ACTORS)}
    refs = {k: read_net(f) for k, f in models.items()}
    source_files = [
        source,
        fit.OUT,
        "g133_attribution.py",
        "g133_confirm.py",
        "g131_train.py",
        "../sts2-rs/crates/sts2-e2e/src/contracts.rs",
        *(f / "scratch.pt" for f in models.values()),
    ]
    report = {"files": {str(p): digest(Path(p)) for p in source_files}}
    items = [r for r in bank.records("hold") if r["tag"] == "combat"]
    group = {}
    for r, expected in zip(items, summary["hashes"], strict=True):
        h, s = r["hero"], r["opening"]
        path = check.ROOT / f"{h}-{s}.z"
        if digest(path) != expected:
            raise ValueError("fresh stream changed")
        group[(h, s)] = bank.src.read(path)
    cache = fit.old.cache(items, read_net(fit.old.first.data.PARENT), Counter())
    scales = json.loads(fit.OUT.read_text())["groups"]
    for key, rows in cache.items():
        h = key.split("/")[0]
        scale = scales[key]["late"][1]
        records = []
        for i in range(0, len(rows), 32):
            records.extend(results(rows[i : i + 32], group, scale, refs))
        agg = {k: paired([r[k] for r in records]) for k in records[0]}
        for metric, tgt in [("held", "rare"), ("mass", "rare_mass")]:
            if (
                abs(
                    sum(agg[k + "/" + metric][0] for k in KINDS)
                    - summary[h]["metrics"][tgt][0]
                )
                > 1e-7
            ):
                raise ValueError("action attribution drift")
        report[h] = {"n": len(records), "metrics": agg}
        print(h, len(records), {k: round(v[0], 5) for k, v in agg.items()}, flush=True)
    Path("results/graph133-attribution.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
