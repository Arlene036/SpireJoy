"""Controlled late curriculum. Restore the same prefixes and ablate W only."""

import sys
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g121_play as main
from g26_eval import HEROES, encode, identity
from v8_collect import digest

BASE, TEST, REF, file = main.BASE, main.TEST, main.REF, main.file
EXTRA = ("no_win", "finals")
NEW = (*main.NEW, *EXTRA)
ARMS = {**main.ARMS, **{k: main.Actor(k, horizon="long") for k in EXTRA}}
PAIRS = [*main.PAIRS, ("no_win", "joint"), ("finals", "joint"), ("finals", "no_win")]
original = main.folder
OUT = Path("results/graph121-curriculum.json")


def folder(a):
    if a.arm in EXTRA:
        return BASE / a.arm / "step203"
    return original(a)


def settings(*args, **kwargs):
    with patch.multiple(main, ARMS=ARMS, folder=folder):
        return main.settings(*args, **kwargs)


def stamp(k):
    with patch.multiple(main, ARMS=ARMS, folder=folder):
        d = main.stamp(k)
    if k in EXTRA:
        for f in (Path(__file__), Path("GRAPH121_LATE.md")):
            d["code"][f.name] = digest(f)
    return d


def binding():
    return patch.multiple(
        main.runner, ARMS=ARMS, BASE=BASE, settings=settings, TEST=TEST, stamp=stamp
    )


def read(k):
    with binding():
        return main.runner.read(k)


def credit(y, include):
    from g121_bank import FIELDS

    return 0.5 * (
        y[:, :, FIELDS.index("J")] + int(include) * y[:, :, FIELDS.index("won")]
    )


def shrink(y):
    if len(y) < 2 or not np.isfinite(y).all():
        raise ValueError("invalid evidence")
    d = y - y.mean(1, keepdims=True)
    m = d.mean(0)
    return np.sign(m) * np.maximum(0, abs(m) - 0.5 * d.std(0, ddof=1) / np.sqrt(len(y)))


def mix(group, pools, step):
    if len(group) != 32 or len(pools) != 2:
        raise ValueError("wrong batch shape")
    rng = Random(12190000 + step)
    out = list(group)
    for i, h in enumerate(HEROES):
        a = 16 * i
        if any(r["hero"] != h for r in group[a : a + 16]) or any(
            r["hero"] != h for r in pools[i]
        ):
            raise ValueError("hero imbalance")
        out[a + 14 : a + 16] = rng.sample(pools[i], 2)
    return out


def train(k, regular, late):
    import torch

    from g26_train import checkpoint
    from g76_train import read_net
    from g118_train import teacher
    from g120_train import PARENT, SCOPES, STEPS, replay
    from g121_train import Ranked, pairs, sample, update

    net = read_net(PARENT)
    u = Ranked(net, 1, regular)
    replay(net, late, True)
    pools = [[r for r in late if r["hero"] == h] for h in HEROES]
    for r in late:
        y = credit(r["results"], k == "finals")
        r["rank"] = pairs(y)
        r["target"] = teacher(r["prob"].astype(float), shrink(y), u.tau)
    root = folder(ARMS[k])
    root.parent.mkdir(exist_ok=True)
    with (root.parent / "train.jsonl").open("x") as f:
        for i in range(STEPS):
            group = mix(sample(u, i), pools, i)
            print(encode(update(u, net, group, i)), file=f)
    build = read_net(folder(ARMS["joint"])).state_dict()
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name.startswith(SCOPES[10]):
                p.copy_(build[name])
    checkpoint(net, root)
    print(k, "done", flush=True)


def source():
    from g121_train import OUT as TRAIN

    return {
        str(p): digest(p)
        for p in (
            TRAIN,
            Path(__file__),
            Path("GRAPH121_LATE.md"),
            BASE / "late/complete.json",
        )
    }


def validate():
    import torch

    from g76_train import read_net
    from g120_train import SCOPES, STEPS
    from g121_bank import rows
    from g121_train import logs

    a = read_net(folder(ARMS["joint"])).state_dict()
    control = logs("combat_only")
    late = list(rows("late"))
    pools = [[r for r in late if r["hero"] == h] for h in HEROES]
    z = {"source": source(), "actors": {}}
    expected = []
    for i, t in enumerate(control):
        group = [
            {"hero": h, "opening": s}
            for h, s in zip(
                [h for h in HEROES for _ in range(16)], t["openings"], strict=True
            )
        ]
        expected.append([r["opening"] for r in mix(group, pools, i)])
    for k in EXTRA:
        root = folder(ARMS[k])
        state = read_net(root).state_dict()
        change = [n for n in state if not torch.equal(a[n], state[n])]
        if not change or not all(n.startswith(SCOPES[1]) for n in change):
            raise ValueError("scope")
        import g121_train

        with patch.multiple(g121_train, folder=folder, ARMS=ARMS):
            log = logs(k)
        if (
            len(log) != STEPS
            or [r["openings"] for r in log] != expected
            or any(
                r["index"] != i
                or r["kind"] != 1
                or not np.isfinite(r["kl"] + r["rank"])
                for i, r in enumerate(log)
            )
        ):
            raise ValueError("different batches")
        z["actors"][k] = {
            "tensor": digest(root / "scratch.pt"),
            "weights": identity(root),
            "log": digest(root.parent / "train.jsonl"),
            "changed": change,
        }
    z["different"] = stamp("no_win")["combat"] != stamp("finals")["combat"]
    return z


def run():
    import torch

    import g120_bank
    import g121_bank

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    before = source()
    data = list(g120_bank.rows("train"))
    late = list(g121_bank.rows("late"))
    if not any(
        np.any(credit(r["results"], True) != credit(r["results"], False)) for r in late
    ):
        raise ValueError("no W evidence")
    for k in EXTRA:
        train(k, data, late)
    if before != source():
        raise ValueError("inputs changed")
    OUT.write_text(encode(validate()) + "\n")


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    if sys.argv[1] == "train":
        run()
    else:
        with binding():
            for k in EXTRA:
                main.runner.play(k, int(sys.argv[1]))
