"""Fixed-state ablations and target shifts on matched, independent legal menus."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import g138_diagnostics as diagnostics
import g139_play as play
import g139_train as fit
from g26_eval import encode
from g27_graph import COEFS
from g134_diagnostics import aggregate
from v8_collect import digest


def inspect(t):
    keep = t["case"][2].eq(17).numpy()
    fixed = t["case"][3].numpy() @ COEFS["strong"]
    if keep.sum() < 2 or np.ptp(fixed[keep]) < 1e-6:
        return
    original, centered = (
        t["targets"][k].numpy().astype(float) for k in ("single", "full")
    )
    d = t["dist"]
    stats = {}
    for tag, p in [
        ("old_target", original),
        ("new_target", centered),
        ("local", d["local"]),
        ("joint", d["joint"]),
    ]:
        stats[tag] = float((p - d["guard"]) @ fixed)
    if not np.array_equal(original[~keep], centered[~keep]):
        raise ValueError("take mass changed")
    for key in ("joint", "local"):
        if not np.allclose(
            d[key], d[{"joint": "context", "local": "bridge"}[key]], rtol=0, atol=1e-7
        ):
            raise ValueError("policy changed across search toggles")
    stats["target_change"] = stats["new_target"] - stats["old_target"]
    stats["fitted_change"] = stats["joint"] - stats["local"]
    stats["switch"] = int(d["joint"].argmax() != d["local"].argmax())
    for field in ("full", "quality", "clear", "win"):
        stats[field] = float((d["joint"] - d["local"]) @ t[field].mean(0))
    return stats


def main():
    torch.set_num_threads(1)
    inputs = json.loads(fit.OUT.read_text())
    if inputs["inputs"] != fit.origin():
        raise ValueError("changed training set")
    models = {k: fit.model.read(play.folder(play.ARMS[k])) for k in play.NAMES}
    paths = [
        fit.OUT,
        "g139_retention.py",
        "g138_diagnostics.py",
        "g134_diagnostics.py",
        "g138_model.py",
        "g138_train.py",
        "g139_train.py",
        "g139_play.py",
        "g120_fit.py",
        "g135_transfer.py",
        "g65_panel.py",
    ]
    out = {"actors": {k: play.stamp(k) for k in play.NAMES}}
    extra = {}
    for part in ("train", "hold"):
        paths.extend([fit.prior.bank.mark(part), fit.prior.bosses.bank.mark(part)])
        data, errors = fit.prior.load(part, models["guard"][0])
        changes = fit.label(data, inputs["scale"])
        diagnostics.predict(models, data)
        out[part] = diagnostics.split(data, inputs["scale"])
        out[part]["errors"] = errors
        out[part]["bank"] = json.loads(fit.prior.bank.mark(part).read_text())["counts"]
        pool = defaultdict(list)
        for row in data:
            if row["role"] == "draft":
                info = inspect(row)
                if info is not None:
                    pool[row["hero"]].append((row["opening"], info))
        extra[part] = {
            "changes": changes,
            "active": {h: aggregate(v) for h, v in pool.items()},
        }
        print(part, changes)
    source = {str(p): digest(Path(p)) for p in paths}
    for name, r in [("diagnostics", out), ("retention", extra)]:
        Path(f"results/graph139-{name}.json").write_text(
            encode(dict(r, source=source)) + "\n"
        )


if __name__ == "__main__":
    main()
