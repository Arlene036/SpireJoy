"""Fixed-menu inference checks. Changing the logged bias never changes search worlds."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g131_diagnostics as old
import g132_play as play
import g132_train as fit
from g26_eval import encode
from g76_train import read_net
from g128_train import logits, unpack
from g129_objective import targets
from v8_collect import digest

ACTORS = ("parent", "fixed", *play.CELLS)
COMPARE = (("mixed", "parent"), *(("aligned", k) for k in ACTORS if k != "aligned"))
GAINS = (0.0, 0.25, 0.5, 0.75, 1.0)


def curve(raw, offset, utility, target):
    rows = {}
    for gain in GAINS:
        l = raw + gain * offset
        l = l - np.logaddexp.reduce(l)
        p = np.exp(l)
        sel = target > 0
        field = f"{gain:g}"
        rows[field + "/utility"] = float(p @ utility)
        rows[field + "/cross_entropy"] = float(-target @ l)
        rows[field + "/entropy"] = float(-p @ l)
        rows[field + "/target_kl"] = float(target[sel] @ (np.log(target[sel]) - l[sel]))
        rows[field + "/argmax"] = int(l.argmax() != raw.argmax())
    return rows


def gains(items, nets, scale, late):
    out = []
    for pos in range(0, len(items), 32):
        block = items[pos : pos + 32]
        args, _, _ = unpack([r["case"] for r in block])
        bare = {
            k: logits(v, *args[:-1], torch.zeros_like(args[-1]), True).double().numpy()
            for k, v in nets.items()
        }
        edge = (args[-1][..., 0] / 0.30).double().numpy()
        for i, r in enumerate(block):
            q = r["q"].mean(0) if late else r["q"]
            t = targets(q, r["prob"], scale)["joint"]
            u = q.mean(0)[:, 1]
            n = r["n_classes"]
            b = edge[i, :n]
            if not np.array_equal(bare["parent"][i, :n], bare["fixed"][i, :n]):
                raise ValueError("fixed combat changed")
            row = {"span": float(np.ptp(b)), "span_10": float(np.ptp(b) >= 10)}
            for k, z in bare.items():
                vals = curve(z[i, :n], b, u, t)
                row.update({k + "/" + f: v for f, v in vals.items()})
                row[k + "/shift"] = vals["1/utility"] - vals["0/utility"]
            out.append(row)
    return old.estimates(out)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    trained = json.loads(fit.OUT.read_text())
    nets = {k: read_net(play.folder(play.ARMS[k])) for k in ACTORS}
    doc = {
        "source": {
            str(p): digest(Path(p))
            for p in (
                fit.OUT,
                "g132_diagnostics.py",
                "g131_diagnostics.py",
                "g130_follow.py",
                "g130_diagnostics.py",
                "g120_fit.py",
                "g65_panel.py",
                fit.old.bank.mark("hold"),
                fit.old.first.data.mark("hold"),
                *(play.folder(play.ARMS[k]) / "scratch.pt" for k in ACTORS),
            )
        }
    }
    with patch.multiple(old, ACTORS=ACTORS, COMPARE=COMPARE):
        for split, load, rows in (
            ("early", fit.old.first.cache, fit.old.first.data.records("hold")),
            ("late", fit.old.cache, fit.old.bank.records("hold")),
        ):
            errors = Counter()
            data = load(rows, nets["parent"], errors)
            doc[split] = {}
            for key, v in data.items():
                late = split == "late"
                scale = trained["groups"][key]["late" if late else "six"]
                stat = old.analyze(v, nets, scale, late)
                if key.endswith("/combat"):
                    stat["curve"] = gains(v, nets, scale, late)
                    # Same search term, different implementation of the masked softmax.
                    for k in ACTORS:
                        for gain, suffix in (("0", "0"), ("1", "")):
                            kl = stat["curve"]["metrics"][
                                k + "/" + gain + "/target_kl"
                            ][0]
                            if (
                                abs(kl - stat["full"]["metrics"][k + suffix + "/kl"][0])
                                > 1e-5
                            ):
                                raise ValueError("incorrect search offset")
                elif abs(stat["full"]["metrics"]["aligned-mixed/kl"][0]) > 1e-8:
                    raise ValueError("build drift")
                doc[split][key] = stat
                print(
                    split,
                    key,
                    len(v),
                    stat["full"]["metrics"]["aligned-mixed/value"],
                    flush=True,
                )
            doc[split + "_errors"] = errors
    Path("results/graph132-diagnostics.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
