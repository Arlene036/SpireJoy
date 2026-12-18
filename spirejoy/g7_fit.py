"""PPO and matched fork gradients through a shared pre-attention graph projection."""

from pathlib import Path

import numpy as np

from g4_data import load, suffixes, targets
from g4_fit import order, safe, signature
from g6_run import graph, tokens
from joy16_rewards import PACKAGE
from kg_fit import RATES, START, STEPS, actor_files, parent, step
from kg_run import GRAPH, ROLES, ROOT, TRAIN, check, config, digest, read, write

LABELS = ("embed7", "noise7")
GAINS = (16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0)
BUDGET = (0.014, 0.026, 0.040)


def features(deck, offers, act, rotate=False):
    rows, _ = tokens(deck, offers, act, {"rotate": False, "scale": 1})
    valid = []
    result = np.zeros((len(offers), 10), np.float32)

    def peak(v, i):
        return max((x[i] for x in v), default=0.0)

    for i, ((kind, vid), (f, h)) in enumerate(zip(offers, rows, strict=True)):
        name = graph()["targets"].get(str(vid))
        if kind != 17 or not name:
            continue
        valid.append(i)
        gap, supply, cover = peak(f, 1), peak(h, 1), peak(h, 2)
        connected = max(gap, supply)
        count = deck.count(name)
        n = len(f)
        result[i] = [
            gap,
            n / (n + 2),
            peak(f, 2),
            peak(f, 3),
            supply,
            cover,
            gap * (1 - cover),
            gap * supply,
            connected * count / (count + 1),
            connected * (act - 1) / 2,
        ]
    if rotate and valid:
        result[valid] = result[valid[1:] + valid[:1]]
    return result


def attach(b, menus, rotate=False):
    import torch

    rows = [torch.from_numpy(features(*menus[j], rotate)) for j in b["ids"]]
    if [len(x) for x in rows] != b["legal"].sum(1).tolist():
        raise ValueError("unaligned menu")
    return {**b, "graph": torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)}


def augment(b, w, scale):
    if b["route"]:
        return b
    x = b["x"]
    pos = b["at"][:, 1:, None].expand(-1, -1, 256)
    rms = x.gather(1, pos).square().mean(-1, keepdim=True).sqrt()
    shift = (b["graph"] @ w) * rms * scale
    return {**b, "x": x.scatter_add(1, pos, shift)}


def effect(net, draft, w, gain):
    import torch

    from loom_net import forward

    with torch.no_grad():

        def predict(scale):
            return torch.cat(
                [
                    torch.nn.functional.pad(
                        forward(net, augment(b, w, scale))[0].softmax(1),
                        (0, cap - b["legal"].shape[1]),
                    )
                    for b in draft
                ]
            )

        cap = max(b["legal"].shape[1] for b in draft)
        p, q = predict(0.0), predict(gain)
        a, c = p.argmax(1), q.argmax(1)
        kinds = torch.cat(
            [
                torch.nn.functional.pad(b["kind"], (0, cap - b["legal"].shape[1]))
                for b in draft
            ]
        )
        ix = torch.arange(len(a))
        return {
            "n": len(p),
            "changed": int((a != c).sum()),
            "switch_kind": int((kinds[ix, a] != kinds[ix, c]).sum()),
            "tv": float(0.5 * (p - q).abs().sum(1).mean()),
        }


def fit(label, parts, menus, logs):
    import torch

    from loom_net import groups

    rotate = label == "noise7"
    data = [attach(b, menus, rotate) if not b["route"] else b for b in parts]
    draft = [b for b in data if not b["route"]]
    net = parent()
    w = torch.nn.Parameter(torch.zeros(10, 256))
    gain = 1.0
    params = groups(net)
    opt = torch.optim.Adam(
        [{"params": v, "lr": RATES[k]} for k, v in params.items()]
        + [{"params": [w], "lr": 0.01}]
    )
    history = []
    for j in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        train = j < STEPS
        row = step(net, [augment(b, w, gain) for b in data], train)
        if (j == 0 and row["max_log_error"] > 0.003) or not safe(row):
            raise ValueError((label, j, row))
        if train:
            row["ppo_grad"] = float(w.grad.norm())
        row.update(
            order=order(net, [augment(b, w, gain) for b in draft], train),
            scale=gain,
            unit=effect(net, draft, w, 1.0),
            adjusted=effect(net, draft, w, gain),
        )
        history.append(row)
        print(label, j, row, flush=True)
        if train:
            opt.step()
            with torch.no_grad():
                for gain in GAINS:
                    if (
                        step(net, [augment(b, w, gain) for b in draft], False)[
                            "values"
                        ][0][1]
                        <= BUDGET[j]
                    ):
                        break
    out = ROOT / label
    out.mkdir(exist_ok=True)
    files = actor_files(out)
    for i, path in enumerate(files):
        net.export(path, i == 1, label, draft=i == 2)
    torch.save({"model": net.state_dict(), "adapter": w.detach()}, out / "joint.pt")
    write(
        out / "relation.json",
        {"projection": w.detach().tolist(), "scale": gain, "rotate": rotate},
    )
    write(
        out / "summary.json",
        {
            "actors": list(map(digest, files)),
            "start": digest(START),
            "model": digest(PACKAGE),
            "source": [digest(Path(f)) for f in (__file__, "g4_data.py", "g6_run.py")],
            "inputs": config("parent", 0, True),
            "graph": digest(GRAPH),
            "collection": signature(),
            "data": logs,
            "relation": digest(out / "relation.json"),
            "history": history,
        },
    )


def main():
    import torch

    torch.set_num_threads(3)
    parts, _, pay, logs = load(parent())
    targets(parts, pay, suffixes(logs), 1)
    menus = {}
    src = check("parent", 0, True)
    for h, role in enumerate(ROLES):
        for s in TRAIN:
            (g,) = read(src / f"{role}-{s}.gz")
            for (act, _, offers, _, i), (j, deck, _, _) in zip(
                g["picks"], g["kg"], strict=True
            ):
                if i != j:
                    raise ValueError("order")
                menus[(h, s), i] = deck, offers, act
    for label in LABELS:
        fit(label, parts, menus, logs)


if __name__ == "__main__":
    main()
