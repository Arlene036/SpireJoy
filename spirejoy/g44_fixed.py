"""Replay untouched states. Separate direct graph effects and local transfer."""

import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from g26_eval import HEROES, encode, identity
from g26_model import batch
from g33_fixed import interval, prob
from g35_stage_audit import state
from g41_resume import make
from g44_data import OUT, PRE
from g44_play import OLD, POLICIES, collect
from g44_probe import BIN
from g44_train import KINDS, load, projection, values
from v8_collect import digest
from v9_data import decode


@torch.no_grad()
def predict(rows, p, *, zero=False):
    net, _ = make()
    net.load_state_dict(state(p))
    net.eval()
    w = p / "numeric.json"
    coef = torch.tensor(json.loads(w.read_text())) if w.exists() and not zero else None
    with TemporaryDirectory() as d:
        if net.export(Path(d)) != identity(p):
            raise ValueError("export does not match trained actor")
    logits = []
    for i in range(0, len(rows), 48):
        piece = rows[i : i + 48]
        b, e, old, _ = batch(piece)
        z = net(b, e)
        if coef is not None:
            z += projection(piece, old.shape[1]) @ coef
        logits.extend(
            a[: r["n_classes"]].double().numpy() for a, r in zip(z, piece, strict=True)
        )
    return logits


def score(rows, old, new):
    by = defaultdict(lambda: defaultdict(list))
    flips = 0
    changes = []
    for r, a, b in zip(rows, old, new, strict=True):
        flips += int(a.argmax() != b.argmax())
        x = prob(b) - prob(a)
        changes.append(float(np.abs(x).sum() * 0.5))
        q = values(r).mean(0)
        v = np.asarray(r["returns"]).mean(0)
        for key, arr in [("return", q), ("success", v[:, 0]), ("joy", v[:, 1])]:
            by[key][r["case"]].append(float(x @ arr))
    return {
        "roots": len(by["return"]),
        "menus": len(rows),
        "flips": flips,
        "tv": float(np.mean(changes)),
        **{k: interval([np.mean(y) for y in vals.values()]) for k, vals in by.items()},
    }


def panel():
    data, info = load("panel")
    out = {}
    coeff = np.asarray(json.loads((PRE / "edges.json").read_text())["coefficients"])
    for name, k in KINDS.items():
        group = out[name] = {}
        for hero in HEROES:
            rows = [r for r in data[k] if r["hero"] == hero]
            if not rows:
                continue
            prev = predict(rows, PRE)
            err = max(
                float(np.max(abs(z - r["logits"])))
                for z, r in zip(prev, rows, strict=True)
            )
            if err > 5e-4:
                raise ValueError(err)
            new = predict(rows, OUT / name)
            group[hero] = {"vs_parent": score(rows, prev, new), "max_error": err}
            if k == 2:
                group[hero]["projection_only_effect"] = score(
                    rows, predict(rows, OUT / name, zero=True), new
                )
            if k == 10:
                effect = [np.asarray(r["edge"]) @ coeff for r in rows]
                group[hero]["graph_active"] = sum(int(np.ptp(x) > 1e-7) for x in effect)
                for v in (0, 4):
                    group[hero][f"graph_{v}_vs_1"] = score(
                        rows,
                        new,
                        [a + (v - 1) * e for a, e in zip(new, effect, strict=True)],
                    )
    return {"source": info, "transfer": out}


def trace(policy, h, s):
    with TemporaryDirectory() as t:
        f = Path(t) / "sample"
        with patch("g44_play.BIN", BIN):
            r, g, diagnostics = collect(policy, h, s, 41, save=f)
        if (r, g, diagnostics) != collect(policy, h, s, 41):
            raise ValueError("diagnostic recording changed replay")
        e = {k[0]: k[4] for k in g["kg"]}
        rows = list(decode(f))
        if len(rows) != g["end"]:
            raise ValueError("incomplete diagnostic")
        for row in rows:
            if row["dtype"] == 10:
                row["edge"] = e[row["index"]]
    return rows, diagnostics


def parity():
    result = {}
    for key in ("joint44", "clear44"):
        policy = POLICIES[key]
        groups = defaultdict(list)
        for h in HEROES:
            for i in range(32):
                rows, _ = trace(policy, h, 134012500 + i)
                for row in rows:
                    route = (
                        (3 if row["dtype"] == 2 else 2)
                        if row["is_combat"]
                        else int(row["dtype"] == 10)
                    )
                    groups[route].append(row)
        result[key] = {}
        for route in range(4):
            rows = groups[route]
            logits = predict(rows, policy[route])
            err = max(
                float(np.max(abs(z - r["logits"])))
                for z, r in zip(logits, rows, strict=True)
            )
            if err > 5e-4:
                raise ValueError((key, route, err))
            result[key][str(route)] = {"n": len(rows), "error": err}
        maps = [r for r in groups[0] if r["dtype"] == 9 and r["n_classes"] > 1]
        other = predict(maps, OUT / "draft")
        result[key]["map_ablation"] = {
            "n": len(maps),
            "shared_flips": sum(
                int(z.argmax() != r["logits"].argmax())
                for z, r in zip(other, maps, strict=True)
            ),
        }
    return result


def example():
    p = OLD["combine43"]
    rows, diag = trace((p, p, p, None), "Silent", 133701189)
    (target,) = [x for x in diag if x[:2] == [1, 99]]
    if target[-1] != [0, 15360, 0, 0]:
        raise ValueError("different option order")
    (r,) = [
        r
        for r in rows
        if r["dtype"] == 2
        and r["n_classes"] == 4
        and np.allclose(r["logits"], target[3])
    ]
    options = {
        "old": r["logits"].astype(float),
        "parent": predict([r], PRE)[0],
        "choice": predict([r], OUT / "choice")[0],
        "no_projection": predict([r], OUT / "choice", zero=True)[0],
        "clear": predict([r], OUT / "choice_clear")[0],
    }
    return {k: prob(v).tolist() for k, v in options.items()}


def main():
    out = panel()
    out.update(probe=digest(BIN), parity=parity(), case=example())
    Path("results/graph44-fixed.json").write_text(encode(out) + "\n")
    print(out["case"])


if __name__ == "__main__":
    main()
