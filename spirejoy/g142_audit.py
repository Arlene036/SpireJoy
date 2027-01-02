"""Recompute the exported policies, including search-free and mapped decisions."""

import json
from pathlib import Path
from unittest.mock import patch

import torch

import g129_audit as old
import g138_model as model
import g142_play as play
from g26_eval import encode
from g69_policy import policy as old_policy
from g69_policy import project
from v8_collect import digest


def actor(k):
    net = model.Actor(play.folder(play.ARMS[k]))
    if k in play.NEW:
        conf = json.loads(play.material(k).read_text())
        net.gate142 = conf.get("gate142")
        if k == "bare":
            net.link.zero_()
        if k in ("bare", "input"):
            net.edges.zero_()
    return net


def gated(z, x, card, bias, w):
    peak = z.masked_fill(~card, -1e7).max(1, keepdim=True).values
    advantage = bias.masked_fill(~card, 0).max(1, keepdim=True).values
    v = (
        x @ w[:10]
        + (z - peak).clamp(-3, 0) * w[10]
        + (bias - advantage).clamp(-2, 0) * w[11]
        + w[12]
    )
    return project(z, bias * 2 * v.sigmoid(), card, 0.35)


def policy(net, b, e, style):
    if (
        getattr(net, "gate142", None) is None
        or b.is_combat.all()
        or not b.dtype.eq(10).any()
    ):
        return old_policy(net, b, e, style)
    bias = e @ net.edges
    z = net(b, e) - bias
    take = (b.cls_kind == 17) & (b.dtype[:, None] == 10)
    return gated(z, e, take, bias, e.new_tensor(net.gate142)), z


def sample(k, h, s, run):
    for tag, row in old.sample(k, h, s, run):
        if tag == "combat":
            row["edge"][:, 0] *= play.multiplier(k)[int(row["dtype"] == 2)]
        yield tag, row


def main():
    torch.set_num_threads(1)
    out = {
        "dependencies": {
            p: digest(Path(p))
            for p in (
                "g142_audit.py",
                "g142_gate.py",
                "g138_model.py",
                "g129_audit.py",
                "g104_audit.py",
                "g103_audit.py",
                "g89_audit.py",
                "g57_validate.py",
                "g69_policy.py",
                "g122_gain.py",
            )
        },
        "parity": {},
    }
    with (
        torch.no_grad(),
        patch.multiple(old, ARMS=play.ARMS, gains=play.gains),
        patch.multiple(old.panel, ARMS=play.ARMS, folder=play.folder),
        patch.multiple(
            old.sampling,
            actor=actor,
            policy=policy,
            sample=sample,
            ARMS=play.ARMS,
            settings=play.settings,
            stamp=play.stamp,
            COLD=play.ARMS,
            SWAPS={},
            corrected=lambda k: k not in play.REF,
        ),
    ):
        for k in play.ARMS:
            out["parity"][k] = old.sampling.validate(k)
            print(k, "ok", flush=True)
    Path("results/graph142-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
