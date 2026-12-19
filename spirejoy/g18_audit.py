"""Measure what changes when only the continuation combat actor changes."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g11_eval import wait_for
from g15_model import signal
from g17_reliability import conflict, menu, summarize
from g17_repeat import bootstrap, repeat
from g17_towers import group
from g18_collect import OUT, ROLES, TRAIN, digest, read, write
from g18_data import manifest, receipt
from g18_fit import ROOT, model, validated

ARMS = ("guide", "stale")


def parameters():
    import torch

    def load(k):
        validated(k)
        state = torch.load(
            ROOT / model(k) / "joint.pt", map_location="cpu", weights_only=True
        )
        return {**state.pop("model"), **state}

    a, b = map(load, ARMS)
    if set(a) != set(b):
        raise ValueError("different architecture")
    counts = Counter(group(k) for k in a)
    changed = Counter(group(k) for k in a if not torch.equal(a[k], b[k]))
    return {"counts": counts, "changed": changed}


def labels(k):
    wait_for(ROOT / model(k) / "summary.json")
    if manifest(k) != json.loads(receipt(k).read_text())["inputs"]:
        raise ValueError("unverified labels")
    return json.loads((OUT / k / "labels.json").read_text())


def paired(p, r, y, targets):
    _, _, _, raw, x, z = r
    u = signal(np.array(x))
    mask = np.array([k == 17 and str(v) in targets for k, v in p[2]])
    diff = conflict(np.array(raw), u, mask)
    out = repeat(y["stale"], y["guide"])
    if diff is not None:
        out.update(
            nconflict=1,
            delta=float((y["guide"][:, :, 2] - y["stale"][:, :, 2]).mean(0) @ diff),
        )
    return out, {k: menu(raw, x, z, p[2], v, targets) for k, v in y.items()}


def results(rows):
    values = list(rows.values())
    out = bootstrap(values)
    n = len(values)
    x = np.array([[v["delta"], v["nconflict"]] for v in values])
    boot = x[np.random.default_rng(189).integers(n, size=(5000, n))].sum(1)
    t, d = x.sum(0)
    if d:
        a, b = boot[boot[:, 1] > 0].T
        out["conflict_shift"] = [
            float(t / d),
            *np.quantile(a / b, [0.025, 0.975]).tolist(),
        ]
    return out


def main():
    import torch

    torch.set_num_threads(1)
    data = {k: labels(k) for k in ARMS}
    targets = graph()["targets"]
    groups = (*ROLES, "all")
    stats = {h: {k: defaultdict(Counter) for k in ARMS} for h in groups}
    pairs = {h: defaultdict(Counter) for h in groups}
    for s in TRAIN:
        for h in ROLES:
            tag = f"{h}-{s}"
            records = {k: data[k][tag] for k in ARMS}
            a, b = records.values()
            if (
                a["files"][1] != b["files"][1]
                or a["natural"] != b["natural"]
                or set(a["roots"]) != set(b["roots"])
            ):
                raise ValueError("unmatched prefixes")
            path = OUT / "guide" / (tag + ".gz")
            if digest(path) != a["files"][0]:
                raise ValueError("wrong menu file")
            g = read(path)[0]
            for p, r in zip(g["picks"], g["kg"], strict=True):
                if p[-1] != r[0]:
                    raise ValueError("unaligned menu")
                idx = str(p[-1])
                if idx not in a["roots"]:
                    continue
                change, arms = paired(
                    p,
                    r,
                    {k: np.array(v["roots"][idx]) for k, v in records.items()},
                    targets,
                )
                for name in (h, "all"):
                    pairs[name][s].update(change)
                    for k, v in arms.items():
                        stats[name][k][s].update(v)
    report = {
        "parameters": parameters(),
        "change": {h: results(pairs[h]) for h in groups},
        "reliability": {h: {k: summarize(stats[h][k]) for k in ARMS} for h in groups},
    }
    print(report["parameters"], report["change"]["all"])
    write(Path("results/graph18-audit.json"), report)


if __name__ == "__main__":
    main()
