"""Check the unassisted combat policy and full starts for the exploratory control."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import numpy as np
import torch

import g109_report as common
import g129_audit as audit
import g129_bank as data
import g129_guard as control
import g129_play as base
from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g65_panel import paired
from g66_picks import counts
from g76_train import read_net
from g91_report import COMMUNITY
from g111_release import verify
from g120_fit import estimates
from g128_train import PRIVATE, logits, unpack
from g129_scale import run as scale
from g129_train import cache
from v8_collect import digest

OUT = Path("results/graph129-guard.json")
ACTORS = ("parent", "joint", "guard")


def validate():
    m = json.loads(control.OUT.read_text())
    verify(m["source"])
    root = base.folder(base.ARMS["guard"])
    if m["weights"] != identity(root) or digest(root / "scratch.pt") != m["tensor"]:
        raise ValueError("guard artifact mismatch")
    ref = read_net(base.folder(base.ARMS["joint"]))
    model = read_net(root)
    changed = [
        n
        for n, v in model.state_dict().items()
        if not torch.equal(ref.state_dict()[n], v)
    ]
    if not changed or any(not n.startswith(PRIVATE["combat"]) for n in changed):
        raise ValueError("changed build pathway")
    with (
        patch.object(audit, "ARMS", base.ARMS),
        patch.multiple(audit.panel, ARMS=base.ARMS, folder=base.folder),
        patch.multiple(
            audit.sampling,
            actor=audit.panel.actor,
            sample=audit.sample,
            ARMS=base.ARMS,
            settings=base.settings,
            stamp=base.stamp,
            COLD=base.ARMS,
            SWAPS={},
            corrected=lambda _: True,
        ),
    ):
        return audit.sampling.validate("guard")


def menus(rows, nets):
    cells = []
    for j in range(0, len(rows), 32):
        group = rows[j : j + 32]
        args, _, mask = unpack([r["case"] for r in group])
        choices = {}
        for k, net in nets.items():
            z = logits(net, *args, True)
            for mode, offset in (("raw", args[-1][:, :, 0] / 0.30), ("full", 0)):
                choices[k + "/" + mode] = (
                    (z - offset).masked_fill(mask, -1e7).double().softmax(1).numpy()
                )
        for i, r in enumerate(group):
            end = r["cls_kind"] == 3
            n = len(end)
            if not np.allclose(choices["parent/full"][i, :n], r["prob"], atol=5e-5):
                raise ValueError("mismatched menus")
            metrics = {}
            val = r["q"].mean(0)
            for key, arrays in choices.items():
                p = arrays[i, :n]
                mode = key.split("/")[1]
                metrics[key + "/end"] = float(p[end].sum())
                metrics[key + "/peak"] = float(p.max())
                for name, idx in (("progress", 0), ("value", 1)):
                    metrics[key + "/" + name] = float(
                        (p - choices["parent/" + mode][i, :n]) @ val[:, idx]
                    )
            for mode in ("full", "raw"):
                for name in ("value", "progress", "end"):
                    metrics["diff/" + mode + "/" + name] = (
                        metrics["guard/" + mode + "/" + name]
                        - metrics["joint/" + mode + "/" + name]
                    )
            cells.append(metrics)
    return estimates(cells)


@torch.no_grad()
def study():
    torch.set_num_threads(1)
    with control.scope():
        files = [
            control.OUT,
            "g129_guard_eval.py",
            "g129_audit.py",
            "g129_scale.py",
            data.mark("hold"),
            *[base.file(k) for k in ACTORS],
        ]
        doc = {"source": {str(f): digest(Path(f)) for f in files}, "parity": validate()}
        nets = {k: read_net(base.folder(base.ARMS[k])) for k in ACTORS}
        groups = cache(
            (r for r in data.records("hold") if r["tag"] == "combat"),
            nets["parent"],
            Counter(),
        )
        games = {k: base.read(k) for k in ACTORS}
        doc["verified_wins"] = [
            common.review("guard", r, base.settings)
            for rs in games["guard"].values()
            for r in rs
            if r["won"]
        ]
        doc["scale"] = scale("guard")
        ref = json.loads(COMMUNITY.read_text())["community"]
        for h in HEROES:
            if any([r["opening"] for r in v[h]] != base.TEST for v in games.values()):
                raise ValueError("mismatched seeds")
            with patch.object(
                common, "PAIRS", [("guard", "joint"), ("guard", "parent")]
            ):
                doc[h] = common.summarize(games, h)
            doc[h]["menus"] = menus(groups[h + "/combat"], nets)
            fields = list(ref[h])
            doc[h]["fields"] = fields + ["skip"]
            doc[h]["picks"] = (
                counts(games["guard"][h], fields, load_vocab())
                .sum(0)
                .astype(int)
                .tolist()
            )
            for k in ("parent", "joint"):
                doc[h]["comparisons"]["guard-" + k]["J"] = paired(
                    [
                        a["complete_j"] - b["complete_j"]
                        for a, b in zip(games["guard"][h], games[k][h], strict=True)
                    ]
                )
        OUT.write_text(encode(doc) + "\n")


if __name__ == "__main__":
    study()
