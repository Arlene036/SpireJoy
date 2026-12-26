"""Check deployed scores and transfer on fixed menus independent of training."""

import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g33_fixed import interval, prob
from g44_fixed import predict
from g44_train import values
from g45_data import OUT, START
from g45_play import ARMS, collect
from g45_train import DRAFT, FIGHT, bias, combat, dataset, inputs
from v9_data import decode


def infer(rows, name):
    w = json.loads((OUT / name / "model.json").read_text())
    flat = np.concatenate([inputs(r, w["graph"]) for r in rows])
    state = flat @ np.array(w["w"], dtype=np.float32).T + np.array(w["b"], np.float32)
    score = (state / (1.0 + np.exp(-state.clip(-80, 80)))) @ np.array(
        w["out"], np.float32
    )
    if not np.isfinite(score).all():
        raise ValueError("invalid logits")
    split = np.cumsum([r["n_classes"] for r in rows])
    if split[-1] != len(score):
        raise ValueError("mismatched predictions")
    return [
        r["baseline"].astype(float) + v
        for r, v in zip(rows, np.split(score, split[:-1]), strict=True)
    ]


def compare(rows, pred, fight):
    by = defaultdict(lambda: defaultdict(list))
    cond = defaultdict(list)
    flips = 0
    for r, z in zip(rows, pred, strict=True):
        key = r["case"]
        a = r["baseline"]
        p0, p1 = prob(a.astype(float)), prob(z)
        change = p1 - p0
        by["tv"][key].append(0.5 * np.abs(change).sum())
        flips += int(a.argmax() != z.argmax())
        v = np.asarray(r["returns"]).mean(0)
        for n, q in (
            ("clear", v[:, 0]),
            ("joy", v[:, 1]),
            ("score", (combat(r, "tactical") if fight else values(r)).mean(0)),
        ):
            by[n][key].append(change @ q)
        if fight:
            opt = r["cont"][r["cls_tok"]].astype(float)
            b = opt[:, 17] > 0
            if b.any() and (opt[:, 16] > 0).any():
                incoming = r["cont"][:, 39].max()
                cond["incoming" if incoming > 0 else "safe"].append(
                    [p0[b].sum(), p1[b].sum()]
                )
            by["hit"][key].append(change @ v[:, 3])
            by["absorbed"][key].append(change @ v[:, 4])
            by["immediate_clear"][key].append(change @ v[:, 5])
        else:
            skip = r["cls_kind"] == 18
            if skip.any():
                q = values(r)
                cond["eligible"].append(
                    [p0[skip].sum(), p1[skip].sum(), int(skip[z.argmax()])]
                )
                if ((q[:, skip] - q[:, ~skip]) > 1e-9).all():
                    cond["dominant"].append(
                        [p0[skip].sum(), p1[skip].sum(), int(skip[z.argmax()])]
                    )
            edge = bias(r)
            if np.ptp(edge) > 1e-7:
                by["match_without_bias"][key].append(
                    (prob(z - edge) - prob(a.astype(float) - edge)) @ edge
                )
    stats = {n: interval([np.mean(x) for x in rec.values()]) for n, rec in by.items()}
    return {
        "menus": len(rows),
        "top_changed": flips,
        "paired": stats,
        "conditional": {
            k: {"n": len(v), "average": np.mean(v, axis=0).tolist()}
            for k, v in cond.items()
        },
    }


def measures():
    data = {}
    for group, names in (("draft", DRAFT), ("turn", FIGHT)):
        rows, info = dataset("panel", group)
        data[group] = info
        for name in names:
            data[name] = {}
            for hero in HEROES:
                test = [r for r in rows if r["hero"] == hero]
                data[name][hero] = compare(test, infer(test, name), group == "turn")
    return data


def parity(name, n):
    _, turn, draft = ARMS[name]
    groups = defaultdict(list)
    with TemporaryDirectory() as tmp:
        for h in HEROES:
            for i in range(n):
                f = Path(tmp) / "rows"
                r, g, d = collect(name, h, 135020000 + i, 41, save=f)
                if (r, g, d) != collect(name, h, 135020000 + i, 41):
                    raise ValueError("writer changed trajectory")
                rows = list(decode(f))
                if len(rows) != g["end"]:
                    raise ValueError("trace truncated")
                edges = {x[0]: x[4] for x in g["kg"]}
                for row in rows:
                    if row["dtype"] == 10:
                        row["edge"] = edges[row["index"]]
                    route = (
                        (3 if row["dtype"] == 2 else 2)
                        if row["is_combat"]
                        else int(row["dtype"] == 10)
                    )
                    groups[route].append(row)
    results = {}
    for i, rows in sorted(groups.items()):
        scores = predict(rows, START[i])
        for r, z in zip(rows, scores, strict=True):
            r["baseline"] = z.astype(np.float32)
        head = {1: draft, 2: turn}.get(i)
        if head:
            scores = infer(rows, head)
        err = max(
            float(np.max(np.abs(s - r["logits"])))
            for s, r in zip(scores, rows, strict=True)
        )
        if err >= 5e-4:
            raise ValueError((name, i, err))
        results[str(i)] = {"n": len(rows), "error": err}
    return results


def main():
    torch.set_num_threads(1)
    data = measures()
    print("panel scored", flush=True)
    data["parity"] = {
        k: parity(k, 8 if k == "joint45" else 3)
        for k in (
            "joint45",
            "parent45",
            "off45",
            "combinedBlind45",
            "shift45",
            "relative45",
            "clear45",
            "mixed45",
        )
    }
    Path("results/graph45-fixed.json").write_text(encode(data) + "\n")
    print("parity passed")


if __name__ == "__main__":
    main()
