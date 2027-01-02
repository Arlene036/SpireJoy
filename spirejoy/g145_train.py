"""Hold labels and rank loss fixed. Remove the replay offset from the combat KL student."""

import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g141_train as towers
import g142_train as parent
import g143_train as prior
import g144_train as control
import g145_play as play
from g26_eval import encode, identity
from g128_train import unpack
from g133_train import independent
from g134_train import kl
from g138_model import predict
from v8_collect import digest

OUT = Path("results/graph145-training.json")


KEYS = ("parent", "joint")
label = control.label
locked_objective = control.objective


def origin():
    if json.loads(control.OUT.read_text())["inputs"] != control.origin():
        raise ValueError("changed data or parent")
    return {
        f: digest(Path(f))
        for f in [
            str(control.OUT),
            "g144_train.py",
            "g145_train.py",
            "g145_play.py",
            "g145_runner.py",
            "GRAPH145_PLAN.md",
            "g138_model.py",
            "g128_train.py",
            "g133_train.py",
            "g134_train.py",
            "g141_train.py",
            "g143_train.py",
            "g144_targets.py",
        ]
    }


def objective(net, link, group, actor, stats):
    if actor not in KEYS:
        raise ValueError("unknown policy")
    if actor == "parent" or group[0]["role"] != "combat":
        return locked_objective(net, link, group, "joint", stats)
    args, old, pad = unpack([t["case"] for t in group])
    y = pad_sequence([t["targets"]["wide"] for t in group], batch_first=True)
    clean = torch.zeros_like(args[-1])
    raw = predict(net, link, *args[:-1], clean, True)
    main = kl(raw, y, pad).mean()
    keep = kl(raw, independent(old, args[-1], pad), pad).mean()
    stats["combat"] += float(main.detach())
    stats["keep"] += float(keep.detach())
    (0.25 * main + 0.025 * keep).backward()


def fit(ref, rows):
    # Keep the original objective callable under the patched dispatch.
    with patch.multiple(control, KEYS=KEYS, objective=objective):
        return control.fit(ref, rows, False)


def main(mode):
    if mode not in ("fit", "reproduce"):
        raise ValueError(mode)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = origin()
    ref = towers.read_net(towers.START).requires_grad_(False)
    rows, err = towers.base.load("train", ref)
    extra = parent.additional()
    if len(rows) != 3044 or len(extra) != 1061:
        raise ValueError("coverage")
    support = Counter()
    for t in rows:
        if t["opening"] in play.TEST:
            raise ValueError("overlap")
        a = prior.corrected(t)
        if t["family"] == "draft":
            b = prior.corrected(extra[(t["hero"], t["opening"], t["tag"], t["index"])])
            t["blocks"] = np.stack([a.mean(0), b.mean(0)])
        else:
            t["blocks"] = a.reshape(2, 2, -1).mean(1)
        prior.assign(t, extra, support)
    if extra:
        raise ValueError("unused extra outcomes")
    scale = towers.base.scales(rows)
    coverage = towers.base.label(rows, scale)

    baseline = json.loads(control.OUT.read_text())
    if (
        support != baseline["pair_support"]
        or scale != baseline["scale"]
        or coverage != baseline["intervention"]
    ):
        raise ValueError("data drift")
    observations = label(rows)
    print(observations, flush=True)
    nets, links, hist, exposure = fit(ref, rows)
    if (
        observations != baseline["targets"]
        or len(hist) != 16
        or exposure != baseline["exposure"]
        or [v["parent"] for v in hist] != [v["joint"] for v in baseline["history"]]
    ):
        raise ValueError("unmatched training")
    artifacts = {}
    for key in KEYS:
        net, w = nets[key], links[key]
        folder = play.folder(play.ARMS[key])
        if key != "parent" and mode == "fit" and not folder.exists():
            towers.checkpoint(net, folder)
            towers.model.write(folder, w, {})
        towers.check(net, w, folder)
        if key == "joint":
            if not play.material(key).exists() and mode == "fit":
                play.material(key).write_bytes(play.material("parent").read_bytes())
            if play.material(key).read_bytes() != play.material("parent").read_bytes():
                raise ValueError("graph changed")
        artifacts[key] = {
            "changed": towers.compare(ref, net),
            "input_norm": float(w.norm().detach()),
            "weights": identity(folder),
            "tensor": digest(folder / "scratch.pt"),
        }
    if (
        artifacts["parent"] != baseline["artifacts"]["joint"]
        or artifacts["joint"]["tensor"] == artifacts["parent"]["tensor"]
    ):
        raise ValueError("invalid counterfactual")
    for a, b in [("parent", "joint")]:
        if not torch.equal(links[a], links[b]) or any(
            not torch.equal(x, nets[b].state_dict()[k])
            for k, x in nets[a].state_dict().items()
            if not k.startswith(towers.PRIVATE["combat"])
        ):
            raise ValueError("combat regularizer leaked into build weights")
    if origin() != src:
        raise ValueError("changed dependencies")
    out = {
        "inputs": src,
        "intervention": coverage,
        "scale": scale,
        "errors": err,
        "steps": len(hist) * 16,
        "batch_per_tower": towers.base.BATCH,
        "history": hist,
        "exposure": exposure,
        "pair_support": support,
        "artifacts": artifacts,
        "targets": observations,
        "actors": {k: play.stamp(k) for k in play.NEW},
    }
    if mode == "reproduce" or OUT.exists():
        if json.loads(OUT.read_text()) != out:
            raise ValueError("mismatched fit")
        print("matched both towers, graph calibration and training record")
    else:
        OUT.write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
