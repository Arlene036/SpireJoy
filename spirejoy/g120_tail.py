"""Exploratory combat target after noticing a low-prior bottleneck in training only.

Build is identical to joint. Only change combat KL targets for consistently
better actions. Never condition the target on a card name or an action type.
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g120_play as main
from g26_eval import encode, identity
from g120_bank import rows
from v8_collect import digest

BASE, TEST, file = main.BASE, main.TEST, main.file
ARMS = {**main.ARMS, "tail": main.Actor("tail", horizon="long")}
PAIRS = [*main.PAIRS, ("tail", "joint"), ("tail", "parent")]
NEW = (*main.NEW, "tail")
REF = main.REF
ROOT = BASE / "tail"
OUT = Path("results/graph120-tail.json")
original = main.folder


def folder(a):
    return ROOT / "step202" if a.arm == "tail" else original(a)


def binding():
    return patch.multiple(
        main.runner, BASE=BASE, ARMS=ARMS, TEST=TEST, settings=settings, stamp=stamp
    )


def settings(*args, **kwargs):
    with patch.multiple(main, ARMS=ARMS, folder=folder):
        return main.settings(*args, **kwargs)


def stamp(k):
    with patch.multiple(main, ARMS=ARMS, folder=folder):
        d = main.stamp(k)
    if k == "tail":
        d["code"]["g120_tail.py"] = digest(Path(__file__))
    return d


def read(k):
    with binding():
        return main.runner.read(k)


def mix(p, q, y):
    """Transfer 25% only if there is a >.05 advantage on every paired stream."""
    better = (y - (y @ p)[:, None] > 0.05).all(0)
    if not better.any():
        return q
    return 0.75 * q + 0.25 * better / better.sum()


def training():
    import torch

    from g26_train import checkpoint
    from g76_train import read_net
    from g120_train import PARENT, SCOPES, STEPS, Update, locks, per_stream

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = list(rows("train"))
    model = read_net(PARENT)
    fixed = locks()
    u = Update(model, 1, data)
    count = 0
    for r in u.items:
        q = r["target"]
        r["target"] = mix(r["prob"].astype(float), q, per_stream(r["results"]))
        count += int(q is not r["target"])
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "train.jsonl").open("x") as f:
        for step in range(STEPS):
            print(encode(u.step(model, step)), file=f)
    build = read_net(folder(ARMS["build_only"]))
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k.startswith(SCOPES[10]):
                p.copy_(build.state_dict()[k])
    if fixed != locks():
        raise ValueError("changed training inputs")
    checkpoint(model, folder(ARMS["tail"]))
    result = validate()
    assert count == result["changed_targets"]
    OUT.write_text(encode(result) + "\n")
    print(count, "updated combat targets")


def validate():
    import torch

    from g76_train import read_net
    from g120_train import OUT as TRAIN
    from g120_train import SCOPES, locks, per_stream

    path = folder(ARMS["tail"])
    net = read_net(path).state_dict()
    ref = read_net(folder(ARMS["joint"])).state_dict()
    diff = [k for k, v in ref.items() if not torch.equal(v, net[k])]
    if not diff or not all(k.startswith(SCOPES[1]) for k in diff):
        raise ValueError("isolate combat")

    def log(k):
        return list(
            map(json.loads, (BASE / k / "train.jsonl").read_text().splitlines())
        )

    logs = log("tail")
    control = log("combat_only")
    valid = all(
        a["kind"] == 1
        and a["index"] == j
        and a["openings"] == b["openings"]
        and np.isfinite(a["kl"])
        for j, (a, b) in enumerate(zip(logs, control, strict=True))
    )
    info = json.loads(TRAIN.read_text())["actors"]["combat_only"]
    if (
        not valid
        or info["source"] != locks()
        or info["log"] != digest(BASE / "combat_only/train.jsonl")
    ):
        raise ValueError("unmatched budget")
    data = [r for r in rows("train") if r["dtype"] == 1]
    count = sum(
        mix(r["prob"].astype(float), r["prob"], per_stream(r["results"]))
        is not r["prob"]
        for r in data
    )
    return {
        "code": digest(Path(__file__)),
        "log": digest(ROOT / "train.jsonl"),
        "training": digest(TRAIN),
        "changed_targets": count,
        "menus": len(data),
        "changed": diff,
        "weights": identity(path),
        "tensor": digest(path / "scratch.pt"),
    }


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    if sys.argv[1] == "train":
        training()
    else:
        with binding():
            main.runner.play("tail", int(sys.argv[1]))
