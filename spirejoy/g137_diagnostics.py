"""Assess terminal supply, the frozen search and graph before looking at test scores."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import g137_play as play
import g137_train as train
from g26_eval import HEROES, encode
from g76_train import read_net
from g120_fit import conflict
from g128_train import logits, unpack
from g134_diagnostics import aggregate, switched, tv
from g135_transfer import split_test
from v8_collect import digest


@torch.no_grad()
def predict(nets, data):
    for combat in (True, False):
        rows = [t for t in data if (t["role"] == "combat") == combat]
        for i in range(0, len(rows), 32):
            batch = rows[i : i + 32]
            args, _, pad = unpack([t["case"] for t in batch])
            for k, m in nets.items():
                for f in (1, 0, 0.5) if combat else (1, 0, 4):
                    z = logits(m, *args[:-1], args[-1] * f, combat)
                    y = z.double().masked_fill(pad, -1e7).softmax(1).numpy()
                    for t, r in zip(batch, y, strict=True):
                        t.setdefault("dist", {})[
                            k + {1: "", 0: "0", 4: "4", 0.5: "_half"}[f]
                        ] = r[: len(t["p"])]
            for t in batch:
                d = t["dist"]
                if not np.allclose(t["p"], d["guard"], atol=2e-5, rtol=0):
                    raise ValueError("off-policy reference")
                if not combat:
                    other = t["case"][2].ne(17).numpy()
                    if (
                        not np.array_equal(d["tandem"], d["span"])
                        or not np.array_equal(d["immediate"], d["rawone"])
                        or any(
                            not np.allclose(
                                d["tandem"][other], d[k][other], atol=4e-6, rtol=0
                            )
                            for k in ("tandem0", "tandem4")
                        )
                    ):
                        raise ValueError("changed skip probability or unpaired build")


def supply(t):
    w = t["win"]
    b = t["clear"]
    q = b.mean(0)
    n = t["next_clear"].mean(0)
    a = t["full"]
    dy = float(tv(t["targets"]["full"].numpy(), t["targets"]["single"].numpy()))
    return {
        "menus": 1,
        "actions": len(t["p"]),
        "continuations": w.size,
        "boss_won": int(b.sum()),
        "second_reached": int(t["later"].sum()),
        "second_won": int(t["next_clear"].sum()),
        "tied_then_separated": int(((q[:, None] == q) & (n[:, None] != n)).any()),
        "wins": int(w.sum()),
        "any_win": int(w.any()),
        "win_separates": int(np.ptp(w.mean(0)) > 0),
        "boss_separates": int(np.ptp(b.mean(0)) > 0),
        "full_separates": int(np.ptp(a.mean(0)) > 1e-8),
        "changed_target": int(dy > 1e-6),
        "changed_mass": dy,
    }


def compare(t, scale):
    d = t["dist"]
    q = t["full"]
    combat = t["role"] == "combat"
    pairs = [
        ("tandem", "guard"),
        ("tandem", "rawone"),
        ("tandem", "span"),
        ("span", "immediate"),
        ("rawone", "immediate"),
        ("tandem", "tandem0"),
        ("guard", "guard0"),
    ]
    if combat:
        pairs.extend(
            [("tandem_half", "tandem"), ("tandem0", "guard0"), ("tandem0", "span0")]
        )
    else:
        pairs.append(("tandem4", "tandem"))
    fit, other = split_test(q, d["guard"], scale)
    r = {"self": fit, "cross": other}
    for a, b in pairs:
        label = a + "-" + b + "/"
        r[label + "switch"] = switched(d[a], d[b])
        r[label + "tv"] = float(tv(d[a], d[b]))
        for key in (
            "full",
            "single",
            "clear",
            "next_clear",
            "win",
            "quality",
            "later_quality",
        ):
            r[label + key] = float((d[a] - d[b]) @ t[key].mean(0))
    for k in play.NAMES:
        r[k + "/sharp"] = int(d[k].max() >= 0.995)
        r[k + "/top"] = float(d[k].max())
    if combat:
        for k in play.NAMES:
            raw = d[k + "0"]
            goal = t["targets"]["full_raw"].numpy()
            r[k + "/raw_target_tv"] = float(tv(raw, goal))
            x = d[k]
            r[k + "/raw_q"] = float((x - raw) @ q.mean(0))
            r[k + "/preferred_suppressed"] = int(x[raw.argmax()] < 0.001)
            r[k + "/top_agreement"] = int(x.argmax() == raw.argmax())
    return r


def split(data, scales):
    counts = defaultdict(Counter)
    pool = defaultdict(list)
    for t in data:
        h, s = t["hero"], t["opening"]
        key = h + "/" + t["role"]
        sub = key + "/" + t["tag"]
        counts[sub].update(supply(t))
        score = compare(t, scales[t["role"]])
        pool[key].append((s, score))
        pool[sub].append((s, score))
        if t["role"] == "draft":
            d = t["dist"]
            c = conflict(
                t["case"][2].eq(17).numpy(),
                d["guard"],
                d["tandem"],
                d["guard0"],
                d["tandem0"],
                t["full"].mean(0),
            )
            if c:
                pool[h + "/active"].append((s, c))
    return {
        "supply": counts,
        "groups": {k: aggregate(rows) for k, rows in pool.items()},
    }


def main():
    torch.set_num_threads(1)
    inputs = json.loads(train.OUT.read_text())
    if inputs["inputs"] != train.origin():
        raise ValueError("changed training cohort")
    models = {
        k: read_net(play.folder(play.ARMS[k])).requires_grad_(False) for k in play.NAMES
    }
    paths = (
        "g137_diagnostics.py",
        "g134_diagnostics.py",
        "g135_transfer.py",
        "g120_fit.py",
        "g65_panel.py",
        train.OUT,
        *[train.bank.mark(p) for p in ("train", "hold")],
    )
    out = {
        "source": {str(f): digest(Path(f)) for f in paths},
        "actors": {k: play.stamp(k) for k in play.NAMES},
    }
    for part in ("train", "hold"):
        data, errors = train.load(part, models["guard"])
        train.label(data, inputs["scale"])
        predict(models, data)
        out[part] = split(data, inputs["scale"])
        out[part]["errors"] = errors
        out[part]["natural"] = json.loads(train.bank.natural.mark(part).read_text())[
            "counts"
        ]
        out[part]["rescue"] = json.loads(train.bank.rescue.mark(part).read_text())[
            "counts"
        ]
        out[part]["bank"] = json.loads(train.bank.mark(part).read_text())["counts"]
        for h in HEROES:
            print(
                part,
                h,
                out[part]["groups"][h + "/combat"]["stats"]["tandem-guard/full"],
            )
    Path("results/graph137-diagnostics.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
