"""Matched, additional simulation training on top of the joint Scratch 53 actor."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g26_train import checkpoint
from g39_model import Context
from g44_train import Buffer
from g49_train import cycle
from g51_bank import validate
from g52_train import logits, soft, valid
from g53_play import BASE as OLD
from g53_play import validated
from g54_bank import BANK, BASE, name, source, tasks
from g54_terminal import FOLDER, samples
from v8_collect import digest
from v9_data import decode

STEPS = 384
MODES = ("short", "long", "mixed")


def manifest():
    if json.loads((BANK / "source.json").read_text()) != source():
        raise ValueError("source mismatch")
    return {
        "warm": validated("edge"),
        "bank": digest(BANK / "manifest.json"),
        "late": digest(FOLDER / "manifest.json"),
        "code": {
            f: digest(Path(f))
            for f in (
                "g54_train.py",
                "g54_terminal.py",
                "g54_bank.py",
                "g54_runner.py",
                "g54_probe.py",
                "g52_train.py",
                "g39_model.py",
            )
        },
    }


def copy_row(r):
    return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in r.items()}


def data():
    meta = json.loads((BANK / "manifest.json").read_text())
    rng = np.random.default_rng(541201)
    tally = Counter()
    for t in tasks():
        p = name(t)
        info = json.loads(p.read_text())
        if info["task"] != list(t) or digest(p) != meta["data"][p.name]:
            raise ValueError("changed bank")
        tally.update(info["counts"])
        if info["capped"]:
            continue
        z = p.with_suffix(".z")
        if digest(z) != info["trace"]:
            raise ValueError("trace")
        a = info["probes"]
        rng.shuffle(a)
        subset = [
            x
            for kind, limit in [(1, 24), (2, 8)]
            for x in [y for y in a if y[0][3] == kind][:limit]
        ]
        choices = {x[0]: (x, y) for x, y in subset}
        menu = info["draft"]
        for r in decode(Buffer(z)):
            j = r["index"]
            if j in choices:
                x, u = choices.pop(j)
                q = validate(r, x)
                alt = np.asarray(u)
                if q.shape != alt.shape:
                    raise ValueError("unmatched estimates")
                both = np.stack((q, alt) if t[4] == 0 else (alt, q))
                yield dict(copy_row(r), hero=t[1], pay=both.mean(axis=1))
            elif menu and menu[0] == j:
                if r["dtype"] != 10:
                    raise ValueError("decision type")
                q = np.asarray(menu[2]).reshape(2, r["n_classes"], 2)
                yield dict(copy_row(r), hero=t[1], pay=q, edge=menu[1])
                menu = None
        if choices or menu:
            raise ValueError("incomplete targets")
    if tally != meta["counts"]:
        raise ValueError("bad totals")


def return_target(pay, old, use_win, temp):
    # Fixed actor as a reference distribution, with no human actions.
    q = 0.5 * (pay[..., 1] + float(use_win) * pay[..., 0]).mean(0)
    return soft(np.asarray(old, float) + (q - q.max()) / temp)


def labels(r, mode):
    joint = mode == "mixed"
    if not r["is_combat"]:
        return return_target(r["pay"], r["logits"], joint, 0.015)
    if "root" in r:
        return return_target(r["pay"], 0.45 * r["logits"], joint, 0.05)
    q = r["pay"][int(mode != "short")]
    top = (q == q.max()).astype(float)
    return 0.65 * soft(q / 18) + 0.35 * top / top.sum()


def loss(net, items, kind):
    b, e, _, mask = batch(items)
    target = torch.nn.utils.rnn.pad_sequence([r["y"] for r in items], batch_first=True)
    score = logits(net(b, e), mask, b.cls_kind, kind == "draft")
    return torch.nn.functional.cross_entropy(score, target)


def fit(mode, src, regular, late):
    net = Context(True)
    net.load_state_dict(torch.load(OLD / "edge/scratch.pt", weights_only=True))
    if net.edges.count_nonzero():
        raise ValueError("unexpected graph bias")
    for r in regular + late:
        r["y"] = torch.tensor(labels(r, mode), dtype=torch.float32)
    rng = np.random.default_rng(540201)
    streams = []
    for kind, n in [(1, 12), (2, 4), (10, 6)]:
        for h in HEROES:
            group = [r for r in regular if r["dtype"] == kind and r["hero"] == h]
            streams.append((n, cycle(group, n * STEPS, rng)))
    streams.append((4, cycle(late, 4 * STEPS, rng)))
    opt = torch.optim.AdamW(net.parameters(), lr=0.00029, weight_decay=0.005)
    logs = []
    for step in range(STEPS):
        parts = [items[n * step : n * (step + 1)] for n, items in streams]
        groups = [
            [r for part in parts[:4] for r in part],
            parts[4] + parts[5],
            parts[6],
        ]
        opt.zero_grad(set_to_none=True)
        record = []
        for rows, key, w in zip(
            groups, ("combat", "draft", "terminal"), (0.55, 0.35, 0.10), strict=True
        ):
            ce = loss(net, rows, key)
            (w * ce).backward()
            record.append(ce.item())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.7, error_if_nonfinite=True)
        opt.step()
        logs.append(record)
        if (step + 1) % 96 == 0:
            print(mode, step + 1, np.mean(logs[-96:], 0), flush=True)
    dst = BASE / mode
    if src != manifest():
        raise ValueError("unexpected change")
    result = {
        "mode": mode,
        "source": src,
        "steps": STEPS,
        "weights": checkpoint(net, dst),
        "tensor": digest(dst / "scratch.pt"),
        "loss": np.mean(np.asarray(logs).reshape(4, -1, 3), axis=1).tolist(),
        "link": net.link.detach().norm().item(),
    }
    (dst / "training.json").write_text(encode(result))


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows = list(data())
    reg = [r for r in rows if r["is_combat"] or valid(r["cls_kind"])]
    stats = Counter(f"{r['hero']}/{r['dtype']}" for r in reg)
    print(stats, len(rows) - len(reg), flush=True)
    late = list(samples())
    stats.update(
        terminal=len(late),
        nonstandard=len(rows) - len(reg),
        flip_horizon=sum(
            r["is_combat"] and r["pay"][0].argmax() != r["pay"][1].argmax() for r in reg
        ),
        flip_win=sum(
            labels(r, "long").argmax() != labels(r, "mixed").argmax() for r in late
        ),
    )
    print(stats, flush=True)
    src = manifest()
    (BASE / "fit.json").write_text(
        encode({"source": src, "counts": {k: int(v) for k, v in stats.items()}})
    )
    for mode in MODES:
        fit(mode, src, reg, late)


if __name__ == "__main__":
    main()
