"""Replay the two training logs and measure skip mass around each optimizer phase."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import g97_joint as trainer
import g102_train
import g103_train
from g26_eval import HEROES, encode, identity
from g65_panel import paired
from g69_policy import policy
from g97_nav import probabilities
from g100_graph import trace
from g103_draft import CACHE
from g103_play import BASE, home, stamp
from g103_stop import differences
from v8_collect import digest


def split(before, joint, after):
    if not np.array_equal(before[1:], after[:-1]):
        raise ValueError("discontinuous policy")
    a = (joint - before).sum(0)
    b = (after - joint).sum(0)
    total = after[-1] - before[0]
    if not np.allclose(a + b, total, atol=1e-7):
        raise ValueError("incomplete accounting")
    return {"main": a, "transfer": b, "total": total}


def run(k, workers):
    module = {"control": g102_train, "full": g103_train}[k]
    torch.set_num_threads(1)
    with np.load(CACHE, allow_pickle=False) as z:
        rows = [r for r in trace(2) if differences(r, z[str(r["opening"])]) is not None]
    snapshots = []
    joint = trainer.joint
    log = home(k) / "train.jsonl"
    history = list(map(json.loads, log.read_text().splitlines()))
    source = digest(log)

    @torch.no_grad()
    def observe(net):
        p = probabilities(lambda x, e: policy(net, x, e, "split")[0], rows)
        snapshots.append(
            [
                float(v[list(r["cls_kind"]).index(18)])
                for r, v in zip(rows, p, strict=True)
            ]
        )

    def measured(net, *args, **kwargs):
        observe(net)
        stats = joint(net, *args, **kwargs)
        observe(net)
        return stats

    class Tutor(module.Practice):
        def learn(self, data, i):
            stats = super().learn(data, i)
            observe(self.net)
            return stats

    with TemporaryDirectory(dir=BASE) as root:
        with (
            patch.object(module, "BASE", Path(root)),
            patch.object(module, "Practice", Tutor),
            patch.object(trainer, "joint", measured),
        ):
            module.run("full", workers)
        replay = Path(root) / "full"
        entries = list(
            map(json.loads, (replay / "train.jsonl").read_text().splitlines())
        )
        if (
            source != digest(log)
            or entries != history
            or len(entries) != 24
            or identity(replay / "step152") != identity(home(k) / "step152")
        ):
            raise ValueError("training replay drift")
    data = np.array(snapshots).reshape(24, 3, len(rows))
    effects = split(data[:, 0], data[:, 1], data[:, 2])
    ref = Path("results/graph103-stop.json")
    report = {
        "source": digest(Path(__file__)),
        "training": source,
        "reference": digest(ref),
        "actor": stamp(k),
        "matched_batches": len(entries),
        "groups": {},
    }
    for name, item in json.loads(ref.read_text())["groups"].items():
        hero, act = name.split("/")
        assert hero in HEROES
        mask = np.array(
            [r["hero"] == hero and (act == "0" or r["act"] == int(act)) for r in rows]
        )
        if (
            mask.sum() != item["n"]
            or abs(data[-1, 2, mask].mean() - item["same_order"][k][0]) > 1e-6
        ):
            raise ValueError("skip mismatch")
        report["groups"][name] = {
            "n": item["n"],
            "path": data[:, :, mask].mean(2).tolist(),
            "effects": {m: paired(v[mask]) for m, v in effects.items()},
        }
    Path(f"results/graph103-credit-{k}.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
