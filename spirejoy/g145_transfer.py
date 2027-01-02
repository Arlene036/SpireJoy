"""Trace the supported alternatives from label to fitted distribution on training examples."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import g145_train as fit
from g26_eval import encode
from v8_collect import digest

OUT = Path("results/graph145-transfer.json")


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    meta = json.loads(fit.OUT.read_text())
    if meta["inputs"] != fit.origin():
        raise ValueError("origin")
    models = {}
    for k in fit.KEYS:
        folder = fit.play.folder(fit.play.ARMS[k])
        if digest(folder / "scratch.pt") != meta["artifacts"][k]["tensor"]:
            raise ValueError("changed fit")
        models[k] = fit.towers.model.read(folder)
    ref = fit.towers.read_net(fit.towers.START).requires_grad_(False)
    data, _ = fit.towers.base.load("train", ref)
    more = fit.parent.additional()
    support = Counter()
    for t in data:
        x = fit.prior.corrected(t)
        if t["family"] == "draft":
            y = fit.prior.corrected(
                more[(t["hero"], t["opening"], t["tag"], t["index"])]
            )
            t["blocks"] = np.stack([x.mean(0), y.mean(0)])
        else:
            t["blocks"] = x.reshape(2, 2, -1).mean(1)
        best = t["p"] == t["p"].max()
        delta = t["blocks"] - t["blocks"][:, best].max(1, keepdims=True)
        t["wins"] = delta.min(0) > 0.05 + 1e-12
        fit.prior.assign(t, more, support)
    fit.towers.base.label(data, meta["scale"])
    if more or fit.label(data) != meta["targets"]:
        raise ValueError("bad labels")
    counts = defaultdict(Counter)
    for family in ("draft", "prompt", "play"):
        subset = [t for t in data if t["family"] == family and t["wins"].any()]
        for i in range(0, len(subset), 16):
            batch = subset[i : i + 16]
            args, _, _ = fit.unpack([t["case"] for t in batch])
            z = {
                k: fit.predict(m, w, *args, family != "draft")
                for k, (m, w) in models.items()
            }
            if family != "draft":
                z.update(
                    {
                        k + "_raw": v - args[-1][..., 0] / 0.30
                        for k, v in list(z.items())
                    }
                )
            for j, t in enumerate(batch):
                c = counts[t["hero"] + "/" + family]
                c["menus"] += 1
                n = len(t["p"])
                scores = {k: v[j, :n].double().softmax(0).numpy() for k, v in z.items()}
                scores["old_target"] = t["targets"]["full"].numpy()
                scores["target"] = t["targets"]["wide"].numpy()
                mask = t["wins"]
                for k, v in scores.items():
                    c[k + "_mass"] += float(v[mask].sum())
                    c[k + "_top"] += int(mask[v.argmax()])
    if any(x["relaxed"] != counts[k]["menus"] for k, x in meta["targets"].items()):
        raise ValueError("support mismatch")
    out = {
        "source": {
            str(p): digest(Path(p))
            for p in (
                fit.OUT,
                "g145_transfer.py",
                "g145_train.py",
                "g138_model.py",
                "g128_train.py",
            )
        },
        "groups": dict(counts),
    }
    OUT.write_text(encode(out) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
