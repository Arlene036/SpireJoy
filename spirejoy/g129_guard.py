"""Exploratory intervention on the combat update. Recover the unpenalized run first."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g129_play as base
from g26_eval import encode, identity
from g65_play import Actor
from v8_collect import digest

OUT = Path("results/graph129-guard-train.json")
BETA = 0.20


def scope():
    return patch.multiple(
        base,
        NEW=(*base.NEW, "guard"),
        ARMS={**base.ARMS, "guard": Actor("guard", horizon="long")},
    )


def train():
    import torch
    from torch.nn.utils.rnn import pad_sequence

    import g129_train as fit
    from g26_train import checkpoint
    from g76_train import read_net
    from g128_train import PRIVATE, draft_loss, logits, unpack

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    record = json.loads(fit.OUT.read_text())
    if record["inputs"] != fit.locks():
        raise ValueError("changed inputs")
    parent = read_net(fit.data.PARENT)
    joint = read_net(base.folder(base.ARMS["joint"]))
    samples, stats = fit.prepare(fit.data.records("train"), parent)
    if stats != record["data"]:
        raise ValueError("changed samples")
    steps = record["steps"] // fit.EPOCHS
    result = {}
    for beta in (0.0, BETA):
        net = read_net(fit.data.PARENT)
        opt = fit.optimize(net)
        log = []
        for epoch in range(fit.EPOCHS):
            total = [0.0, 0.0]
            batches = fit.batches(
                len(samples["combat"]), fit.WIDTH["combat"], steps, 129001 + 2 * epoch
            )
            for ids in batches:
                cases, y = zip(*(samples["combat"][i] for i in ids), strict=True)
                args, old, mask = unpack(cases)
                goal = pad_sequence(y, batch_first=True)[
                    :, :, base.TRAINED.index("joint")
                ]
                current = logits(net, *args, True)
                offset = args[-1][:, :, 0] / 0.30
                bare = (old - offset).masked_fill(mask, -1e7).softmax(1)
                main = draft_loss(current, mask, goal)
                guard = draft_loss(current - offset, mask, bare)
                total[0] += float(main.detach()) / steps
                total[1] += float(guard.detach()) / steps
                opt.zero_grad(set_to_none=True)
                loss = main + beta * guard if beta else main
                (0.5 * loss).backward()
                for group in opt.param_groups:
                    torch.nn.utils.clip_grad_norm_(
                        group["params"], 0.5, error_if_nonfinite=True
                    )
                opt.step()
            log.append(total)
        for name, v in net.state_dict().items():
            if not name.startswith(PRIVATE["combat"]) and not torch.equal(
                v, parent.state_dict()[name]
            ):
                raise ValueError("unexpected update")
        net.load_state_dict(
            {
                n: x if n.startswith(PRIVATE["combat"]) else joint.state_dict()[n]
                for n, x in net.state_dict().items()
            }
        )
        if not beta and any(
            not torch.equal(v, joint.state_dict()[n])
            for n, v in net.state_dict().items()
        ):
            raise ValueError("unpenalized replay failed")
        result[str(beta)] = log
        print(beta, log, flush=True)
    root = base.folder(base.ARMS["guard"])
    checkpoint(net, root)
    files = [Path(__file__).name, "GRAPH129_GUARD.md", fit.OUT]
    OUT.write_text(
        encode(
            {
                "source": {str(p): digest(Path(p)) for p in files},
                "beta": BETA,
                "epochs": result,
                "steps": record["steps"],
                "replica": "exact",
                "weights": identity(root),
                "tensor": digest(root / "scratch.pt"),
            }
        )
        + "\n"
    )


if __name__ == "__mp_main__":
    scope().start()
    base.binding().start()
elif __name__ == "__main__":
    with scope():
        if sys.argv[1] == "train":
            train()
        else:
            with base.binding():
                base.path("guard", "Silent", 0).parent.mkdir(
                    exist_ok=True, parents=True
                )
                base.runner.play("guard", int(sys.argv[1]))
