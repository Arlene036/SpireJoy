"""Verify token scores before sampling in both transfer towers and the parent."""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode, identity
from g26_model import batch
from g39_model import Context
from g44_fixed import predict
from g45_fixed import infer
from g46_fixed import corrected
from g47_fixed import policies
from g48_play import collect as previous
from g49_bank import BASE, SOURCE, STREAM, bank
from g49_play import collect, config, policy
from g49_train import delta
from v9_data import decode


@torch.no_grad()
def changes(rows, part, scale=1.0):
    net = Context(True)
    p = BASE / part
    net.load_state_dict(torch.load(p / "scratch.pt", weights_only=True))
    net.eval()
    with TemporaryDirectory() as temp:
        if net.export(Path(temp)) != identity(p):
            raise ValueError("different tensor sources")
    result = []
    for i in range(0, len(rows), 48):
        block = rows[i : i + 48]
        b, e, _, _ = batch(block)
        a = delta(net, b, e * scale)
        result.extend(
            x[: r["n_classes"]].double().numpy() for x, r in zip(a, block, strict=True)
        )
    return result


def evaluate(key):
    cfg = config(key)
    by = defaultdict(list)
    panel = bank("panel")
    with TemporaryDirectory() as tmp:
        for hero in HEROES:
            starts = [
                s
                for s, h, _, _, fights, _ in panel
                if hero == h and any(r[1] > 1 for r in fights)
            ]
            for s in starts[:3]:
                path = Path(tmp) / "rows"
                payload = collect(key, hero, s, STREAM, save=path)
                if payload != collect(key, hero, s, STREAM):
                    raise ValueError("trace altered outcome")
                if key == "ref49" and payload != previous(SOURCE, hero, s, STREAM):
                    raise ValueError("different reference")
                _, g, _, _, steps = payload
                edges = {j: e for j, _, _, _, e, _ in g["kg"]}
                first = next((i for i, t, b, _ in steps if t == 1 and b), len(steps))
                seen = False
                for r in decode(path):
                    kind = r["dtype"]
                    if kind not in (1, 10) or r["n_classes"] < 2:
                        continue
                    i = r["index"]
                    if kind == 10:
                        r["edge"] = edges[i]
                        by["draft", cfg["draft"]].append(r)
                    else:
                        boss = steps[i][2]
                        active = {
                            "none": False,
                            "fromboss": i >= first,
                            "once": boss and not seen,
                            "always": True,
                        }[cfg["window"]]
                        seen |= boss
                        by["boss" if boss else "turn", active].append(r)
    out = {}
    for (label, on), rows in by.items():
        pred = predict(rows, policy(key)[1 if label == "draft" else 2])
        for r, z in zip(rows, pred, strict=True):
            r["baseline"] = z.astype(np.float32)
        if label == "draft":
            pred = policies(rows, ["rank47"])["rank47"]
        else:
            pred = corrected(rows, "tactical")
            if label == "boss":
                for r, z in zip(rows, pred, strict=True):
                    r["baseline"] = z.astype(np.float32)
                pred = infer(rows, (BASE.parent / "g47" / "boss").resolve())
            pred = [z / cfg["temperature"] for z in pred]
        if on:
            extra = changes(rows, cfg["part"], cfg["scale"])
            pred = [z + cfg["amplitude"] * d for z, d in zip(pred, extra, strict=True)]
        err = max(
            float(np.max(abs(z - r["logits"]))) for r, z in zip(rows, pred, strict=True)
        )
        if not np.isfinite(err) or err > 5e-4:
            raise ValueError((key, label, on, err))
        out[label + ("_active" if on else "_fixed")] = {
            "menus": len(rows),
            "max_error": err,
        }
    return out


if __name__ == "__main__":
    from g49_dose import EXTRA, install

    install()
    torch.set_num_threads(1)
    data = {}
    for name in (
        "ref49",
        "joint49",
        "once49",
        "blind49",
        "loud49",
        "early49",
        "two49",
        "strong49",
        *EXTRA,
    ):
        data[name] = evaluate(name)
        print(name, data[name], flush=True)
    Path("results/graph49-check.json").write_text(encode(data) + "\n")
