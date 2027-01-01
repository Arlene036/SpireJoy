"""Ablate old-probability weighting in a build-only fit. Never select a deployed policy here."""

from pathlib import Path

import numpy as np
import torch

import g121_bank as late
from g26_eval import HEROES, encode
from g26_train import checkpoint
from g76_train import read_net
from g120_train import Update, per_stream, replay
from g123_bank import rows
from g123_play import ARMS, BASE, folder
from g123_train import DRAFT_STEPS, PARENT
from g123_transfer import describe
from v8_collect import digest

ROOT = BASE / "probe" / "step204"
OUT = Path("results/graph123-probe.json")


def alternative(target, prob, values, tau):
    if (
        not np.isfinite(values).all()
        or values.shape != (3, len(prob))
        or not np.isclose(prob.sum(), 1)
        or not np.isclose(target.sum(), 1)
        or tau <= 0
    ):
        raise ValueError("inconsistent menu")
    prob = prob / prob.sum()
    gain = np.maximum(0, np.median(values - (values @ prob)[:, None], axis=0))
    if gain.max() < 1e-10:
        return target.copy()
    weight = 0.25 * min(1.0, gain.max() / tau)
    return (1 - weight) * target + weight * gain / gain.sum()


def train():
    net = read_net(PARENT)
    update = Update(net, 10, list(rows("train")))
    for r in update.items:
        r["target"] = alternative(
            r["target"], r["prob"].astype(float), per_stream(r["results"]), update.tau
        )
    for s in range(DRAFT_STEPS):
        update.step(net, s)
    checkpoint(net, ROOT)


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    data = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("GRAPH123_PROBE.md")),
        "files": {},
    }
    original = read_net(PARENT)
    for part, menus in (
        ("early", list(rows("hold"))),
        ("later", [r for r in late.rows("fresh") if r["dtype"] == 10]),
    ):
        t = {}
        old = replay(original, menus, True)[0]
        for label, path in (("standard", folder(ARMS["build_only"])), ("probe", ROOT)):
            net = read_net(path)
            data["files"][label] = digest(path / "scratch.pt")
            on = replay(net, menus)[0]
            net.edges.zero_()
            off = replay(net, menus)[0]
            for h in HEROES:

                def select(values, hero=h, source=menus):
                    return [
                        v
                        for r, v in zip(source, values, strict=True)
                        if r["hero"] == hero
                    ]

                metrics = t.setdefault(h, {})
                metrics[label] = describe(select(menus), select(old), select(on))
                metrics[label + "_graph"] = describe(
                    select(menus), select(off), select(on)
                )
        data[part] = t
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train()
    OUT.write_text(encode(report()) + "\n")
