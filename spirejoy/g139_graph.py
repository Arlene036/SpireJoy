"""Does the learned input add to the fixed card rank, or subtract from it?"""

from pathlib import Path

import numpy as np
import torch

import g138_diagnostics as audit
import g139_play as play
import g139_train as train
from g26_eval import HEROES, encode
from g27_graph import COEFS
from g134_diagnostics import aggregate
from v8_collect import digest


def conditional(p, card):
    mass = p[card].sum()
    if not (mass > 0 and np.isfinite(p).all()):
        raise ValueError("missing mass")
    return p[card] / mass


def effects(t, old, new):
    take = t["case"][2].eq(17).numpy()
    bias = t["case"][3].numpy() @ COEFS["strong"]
    if take.sum() < 2 or np.ptp(bias[take]) <= 1e-6:
        return
    result = {}
    for key, d in [("old", old), ("new", new)]:
        for test, comp, ref in (
            ("input", "joint", "mute"),
            ("input_alone", "input_only", "joint0"),
            ("rank", "mute", "joint0"),
            ("both", "joint", "joint0"),
            ("aligned", "joint", "permuted"),
            ("louder", "louder", "joint"),
        ):
            v, u = d[comp], d[ref]
            diff = conditional(v, take) - conditional(u, take)
            b = key + "_" + test
            result[b] = float(diff @ bias[take])
            result[b + "_top"] = int(v.argmax() != u.argmax())
            result[b + "_take"] = float((v - u)[take].sum())
            result[b + "_value"] = float((v - u) @ t["full"].mean(0))
        if (
            abs(result[key + "_both"] - result[key + "_input"] - result[key + "_rank"])
            > 1e-8
        ):
            raise ValueError("cannot reconstruct full effect")
    for test in ("input", "rank", "both", "aligned"):
        for suffix in ("", "_value"):
            k = test + suffix
            result["change_" + k] = result["new_" + k] - result["old_" + k]
    return result


def main():
    torch.set_num_threads(1)
    models = {k: train.model.read(play.folder(play.ARMS[k])) for k in play.NAMES}
    rows = [
        t
        for t in train.prior.load("hold", models["guard"][0])[0]
        if t["role"] == "draft"
    ]
    audit.predict(dict(models, joint=models["local"]), rows)
    old = [t.pop("dist") for t in rows]
    audit.predict(models, rows)
    summary = {}
    for h in HEROES:
        samples = []
        for t, base in zip(rows, old, strict=True):
            if h != t["hero"]:
                continue
            r = effects(t, base, t["dist"])
            if r is not None:
                samples.append((t["opening"], r))
        summary[h] = aggregate(samples)
        print(
            h,
            summary[h]["menus"],
            {
                k: summary[h]["stats"][k]
                for k in ("old_input", "new_input", "new_aligned", "new_louder_value")
            },
            flush=True,
        )
    source = {
        str(x): digest(Path(x))
        for x in (
            "g139_graph.py",
            "g138_diagnostics.py",
            "g138_model.py",
            "g139_train.py",
            "g27_graph.py",
            train.OUT,
            train.prior.bank.mark("hold"),
            train.prior.bosses.bank.mark("hold"),
        )
    }
    Path("results/graph139-conditional.json").write_text(
        encode({"source": source, "heroes": summary}) + "\n"
    )


if __name__ == "__main__":
    main()
