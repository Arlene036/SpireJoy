"""All held decisions, averaged per opening. Compare sampled and top-1 returns."""

import json
from pathlib import Path

import numpy as np
import torch

import g138_model as model
import g140_train as base
import g141_train as towers
import g142_gate as gate
import g142_play as play
import g142_train as calibrator
from g26_eval import HEROES, encode
from g57_context import soft
from g128_train import logits, unpack
from g134_diagnostics import aggregate
from v8_collect import digest

DRAFT = [("joint", k) for k in ("fixed", "input", "bare", "constant", "shuffled")] + [
    ("fixed", "input"),
    ("double", "fixed"),
    ("double", "joint"),
    ("input", "bare"),
    ("constant", "fixed"),
]
COMBAT = {
    "prompt": [("choice", "joint")],
    "play": [("soft", "joint"), ("zero", "joint")],
}


def drafts(row, weights):
    z, x, m = row["z"], row["edge"], row["cards"]
    fake = x.copy()
    fake[m] = np.roll(fake[m], 1, axis=0)
    swap = gate.scale(z, fake, m, weights["joint"])
    return {
        "fixed": gate.project(z, x, m, 1),
        "double": gate.project(z, x, m, 2),
        "bare": gate.project(row["plain"], x, m, 0),
        "input": gate.project(z, x, m, 0),
        "shuffled": gate.project(z, x, m, swap),
        **{k: gate.probabilities(z, x, m, w) for k, w in weights.items()},
    }


def effect(t, a, b):
    i, j = int(a.argmax()), int(b.argmax())
    if not all(np.isfinite(p).all() and np.isclose(p.sum(), 1) for p in (a, b)):
        raise ValueError("distribution mismatch")
    d = {
        "switch": int(i != j),
        "tv": float(abs(a - b).sum() / 2),
        "saturation": int(max(a) >= 0.995) - int(max(b) >= 0.995),
    }
    for key in ("quality", "clear", "passed", "discount"):
        v = t[key]
        d[key] = float((a - b) @ v)
        d["top_" + key] = float(v[i] - v[j])
    return d


def compare(rows, pairs):
    out = {}
    for a, b in pairs:
        out[a + "-" + b] = aggregate(
            [(r["key"][1], effect(r, r["p"][a], r["p"][b])) for r in rows]
        )
    return out


@torch.no_grad()
def combat(role, rows):
    net, _ = model.read(play.folder(play.ARMS["fixed"]))
    roles = [r for r in rows if r["family"] == role]
    result = []
    for i in range(0, len(roles), 32):
        group = roles[i : i + 32]
        args, _, _ = unpack([t["case"] for t in group])
        values = {
            k: logits(net, *args[:-1], a * args[-1], True).double().numpy()
            for k, a in {
                "joint": play.multiplier("joint")[int(role == "prompt")],
                "soft": 0.5,
                "zero": 0.0,
                "choice": 0.0,
            }.items()
        }
        for r_i, t in enumerate(group):
            q = {name: t[name].mean(0) for name in ("quality", "clear", "passed")}
            q["discount"] = t["full"].mean(0)
            result.append(
                {
                    **q,
                    "key": (t["hero"], t["opening"]),
                    "p": {k: soft(z[r_i, : len(t["p"])]) for k, z in values.items()},
                }
            )
    return result


def main():
    torch.set_num_threads(1)
    info = json.loads(calibrator.OUT.read_text())
    weights = {k: v["parameters"] for k, v in info["models"].items()}
    hold, _ = base.load("hold", model.read(towers.START)[0])
    test = {*play.TEST, *(s for _, _, s, *rest in base.bank.jobs("train"))}
    if any(t["opening"] in test for t in hold):
        raise ValueError("overlap")
    draft, coverage, _ = calibrator.panel("hold")
    if len(draft) != sum(t["family"] == "draft" for t in hold):
        raise ValueError("wrong hold coverage")
    for t in draft:
        t["p"] = drafts(t, weights)
    groups = {}
    for role, rows in [("draft", draft), *((r, combat(r, hold)) for r in COMBAT)]:
        for h in HEROES:
            subset = [v for v in rows if v["key"][0] == h]
            groups[h + "/" + role] = compare(
                subset, DRAFT if role == "draft" else COMBAT[role]
            )
            print(
                h,
                role,
                len(subset),
                next(iter(groups[h + "/" + role].values()))["stats"]["discount"],
            )
    files = [
        calibrator.OUT,
        base.bank.mark("hold"),
        "g142_diagnostics.py",
        "g142_train.py",
        "g142_gate.py",
        "g134_diagnostics.py",
        "g140_train.py",
        "g65_panel.py",
    ]
    out = {
        "actors": {k: play.stamp(k) for k in play.NEW},
        "coverage": coverage,
        "groups": groups,
        "source": {str(f): digest(Path(f)) for f in files},
    }
    Path("results/graph142-diagnostics.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
