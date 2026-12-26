"""Separate fitted targets, fixed menus, paired suffixes and independent games."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g52_audit import metrics
from g52_panel import PANEL
from g52_panel import rows as offers
from g52_ppo import Policy
from g52_train import soft, valid
from g53_audit import infer
from g54_late import level_data
from g54_play import stamp
from g54_prefix import BASE, START, TRAIN, load
from g54_roll import read
from g54_tail import BIN, MODES
from g54_terminal import FOLDER, REPS, samples
from g54_train import BANK, labels, manifest
from v8_collect import digest


def describe(values):
    return {
        "n": len(values),
        "act1": sum(v[0] >= 1 for v in values),
        "act2": sum(v[0] >= 2 for v in values),
        "wins": sum(v[1] for v in values),
        "caps": sum(v[4] for v in values),
        "avg_j": float(np.mean([v[5] for v in values])) if values else None,
    }


def population():
    raw = load()
    pairs = read()
    out = {}
    for part, before in [("practice", True), ("diagnostic", False)]:
        out[part] = {}
        for hero in HEROES:
            rs = [
                x[2:] for x in raw if x[0] == hero and (x[1] < START + TRAIN) == before
            ]
            block = [
                x[3] for x in pairs if x[0] == hero and (x[1] < START + TRAIN) == before
            ]
            if len(block) != sum(v[0] >= 1 and not v[4] for v in rs) or any(
                [x[:2] for x in t] != [[0, 0], [0, 50], [1, 0], [1, 50]] for t in block
            ):
                raise ValueError("missing matched continuations")
            out[part][hero] = {
                "natural": describe(rs),
                "one": describe([x[2] for t in block for x in t[::2]]),
                "two": describe([x[2] for t in block for x in t[1::2]]),
            }
    return out


def late(level):
    d = level_data(level)
    roots = Counter((h, s) for h, s, *_ in d["states"])
    out = {
        "states": len(d["states"]),
        "unique": len(roots),
        "distribution": {
            h: sorted(v for (hero, _s), v in roots.items() if hero == h) for h in HEROES
        },
    }
    for w in (0, 50):
        rows = [(h, s, v) for h, s, p, v in d["tries"] if p[-1][-1] == w]
        out[str(w)] = {
            h: describe([v for hero, s, v in rows if hero == h]) for h in HEROES
        }
        out[str(w)].update(
            first=sum(bool(v[7]) for h, s, v in rows),
            last=sum(len(v[7]) >= 2 for h, s, v in rows),
            winning_openings=len({(h, s) for h, s, v in rows if v[1]}),
        )
    out["winning_openings"] = len({(h, s) for h, s, p, v in d["tries"] if v[1]})
    return out


def net(k):
    m = Policy(True)
    m.load_state_dict(torch.load(BASE / k / "scratch.pt", weights_only=True))
    if m.edges.count_nonzero():
        raise ValueError("unexpected graph offset")
    return m.eval()


def terminal(models):
    data = list(samples())
    rows = json.loads((FOLDER / "manifest.json").read_text())
    q = [r["pay"][:, :, 0].mean(0) for r in data]
    on = [i for i, x in enumerate(q) if np.ptp(x) > 0]
    if len(on) != rows["counts"]["spread"]:
        raise ValueError("bad branch counts")
    policy = {
        k: [soft(z.astype(float)) for z in infer(m, data, k)] for k, m in models.items()
    }
    targets = {k: [labels(r, k) for r in data] for k in models}

    def compare(left, right, ix):
        return {
            "n": len(ix),
            "changed": sum(int(left[i].argmax() != right[i].argmax()) for i in ix),
            "tv": float(np.mean([abs(left[i] - right[i]).sum() / 2 for i in ix])),
            "delta_table_w": float(np.mean([(left[i] - right[i]) @ q[i] for i in ix])),
        }

    return dict(
        rows["counts"],
        reps=REPS,
        informative_roots=len({data[i]["root"] for i in on}),
        informative_openings=len({(data[i]["hero"], data[i]["opening"]) for i in on}),
        informative_by_hero=Counter(data[i]["hero"] for i in on),
        target=compare(targets["mixed"], targets["long"], on),
        policy=compare(policy["mixed"], policy["long"], on),
        other=compare(
            policy["mixed"],
            policy["long"],
            [i for i in range(len(data)) if i not in on],
        ),
    )


def draft(models):
    data = [r for r in offers() if valid(r["cls_kind"])]
    result = {}
    for h in HEROES:
        rows = [r for r in data if r["hero"] == h]
        pred = {k: infer(m, rows, k) for k, m in models.items()}
        for k in ["off", "rotate", "gain"]:
            pred[k] = infer(models["mixed"], rows, k)
        result[h] = {
            a + "-" + b: metrics(rows, pred[a], pred[b])
            for a, b in [
                ("mixed", "long"),
                ("long", "short"),
                ("mixed", "off"),
                ("mixed", "rotate"),
                ("gain", "off"),
                ("gain", "mixed"),
            ]
        }
    return result


def tails():
    t = json.loads((BASE / "tails.json").read_text())
    states = level_data(2)["states"]
    rows = t["rows"]
    if (
        t["source"] != {k: stamp(k)["training"] for k in ("single", "guided", "full")}
        or t["runner"] != digest(BIN)
        or t["code"] != digest(Path("g54_tail.py"))
        or [x[:4] for x in rows]
        != [[i, h, s, j] for i, (h, s, *_) in enumerate(states) for j in range(4)]
    ):
        raise ValueError("bad tails")

    def collect(k):
        return {
            h: describe([d[k][0] for i, hero, s, j, d in rows if hero == h])
            for h in HEROES
        }

    def compare(a, b):
        pairs = [(d[a], d[b]) for i, h, s, j, d in rows]
        return {
            "n": len(pairs),
            "first": sum(x[1][0] != y[1][0] for x, y in pairs),
            "path": sum(x[1] != y[1] for x, y in pairs),
            "gains": sum(x[0][1] and not y[0][1] for x, y in pairs),
            "losses": sum(y[0][1] and not x[0][1] for x, y in pairs),
        }

    return {
        "arms": {k: collect(k) for k in MODES},
        "paired": {
            a + "-" + b: compare(a, b)
            for a, b in [("full", "guided"), ("full", "dual"), ("guided", "one")]
        },
    }


def main():
    torch.set_num_threads(1)
    if manifest() != json.loads((BASE / "fit.json").read_text())["source"]:
        raise ValueError("training set changed")
    models = {k: net(k) for k in ("short", "long", "mixed")}
    out = {
        "population": population(),
        "late": [late(i) for i in range(3)],
        "bank": json.loads((BANK / "manifest.json").read_text())["counts"],
        "terminal": terminal(models),
        "draft": draft(models),
        "panel": digest(PANEL / "complete.json"),
        "tails": tails(),
    }
    Path("results/graph54-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
