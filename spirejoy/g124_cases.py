"""Show held graph disagreements, including both tails, without card-name filtering."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g120_train import per_stream, replay
from g124_bank import BASE, FIELDS, binding, execute, offset, rows, settings
from g124_bank import paired as bank
from g124_play import ARMS, folder
from v8_collect import digest

OUT = Path("results/graph124-cases.json")


def example(r, a, b):
    data = r["results"]
    i, j = int(a.argmax()), int(b.argmax())
    if i == j:
        return None
    y = per_stream(data)
    menu = []
    for k, token in enumerate(r["cls_tok"]):
        menu.append(
            {
                "kind": int(r["cls_kind"][k]),
                "id": int(r["cat"][token, 17]),
                "off": float(a[k]),
                "on": float(b[k]),
                "utility": y[:, k].tolist(),
                "clear": int(data[:, k, FIELDS.index("clear")].sum()),
                "stage": int(data[:, k, FIELDS.index("stage")].sum()),
            }
        )
    deck = []
    relics = []
    for sec, t, v in zip(r["sec"], r["cat"], r["cont"], strict=True):
        if sec == 29:
            deck.append([int(t[17]), int(t[1]), round(5 * float(v[14]))])
        if sec == 8 and t[17]:
            relics.append(int(t[17]))
    return {
        "opening": int(r["opening"]),
        "step": int(r["index"]),
        "deck": deck,
        "relics": relics,
        "menu": menu,
        "off": i,
        "on": j,
        "delta": float((y[:, j] - y[:, i]).mean()),
    }


def check(h, z, data):
    source = next(t for t in data if t["hero"] == h and t["opening"] == z["opening"])
    cmd, env = settings("joint", h, z["opening"], False)
    env["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(cmd, env).stdout)
    step = z["step"]
    idx = offset(g, step, False)
    z["floor"] = next(t[1] for t in g["picks"] if t[-1] == step)
    count = len(next(t[1] for t in g["kg"] if t[0] == step))
    if count != sum(d[-1] for d in z["deck"]):
        raise ValueError("deck count mismatch")
    with TemporaryDirectory() as tmp, binding(), patch.object(bank, "REPS", 19):
        dest = Path(tmp) / "more.npz"
        if bank.sweep(cmd, env, g, 10, step, idx, dest) == "cap":
            raise ValueError("incomplete menu")
        with np.load(dest) as x:
            v = x["results"]
        if not np.array_equal(v[:3], source["results"]):
            raise ValueError("unmatched first streams")
    y = per_stream(v[3:])
    z["repeat"] = paired(y[:, z["on"]] - y[:, z["off"]])
    for i, o in enumerate(z["menu"]):
        o["new_utility"] = float(y[:, i].mean())
        for key in ("clear", "stage", "won"):
            o["new_" + key] = int(v[3:, i, FIELDS.index(key)].sum())


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    data = list(rows("hold"))
    net = read_net(folder(ARMS["joint"]))
    on = replay(net, data)[0]
    net.edges.zero_()
    off = replay(net, data)[0]
    result = {
        "source": digest(Path(__file__)),
        "input": digest(BASE / "hold/complete.json"),
    }
    for h in HEROES:
        xs = []
        for r, a, b in zip(data, off, on, strict=True):
            if r["hero"] == h:
                ex = example(r, a, b)
                if ex:
                    xs.append(ex)
        vs = [x["delta"] for x in xs]
        result[h] = {
            "n": len(xs),
            "plus": sum(x > 1e-9 for x in vs),
            "minus": sum(x < -1e-9 for x in vs),
            "gap": paired(vs),
            "low": min(xs, key=lambda d: d["delta"]),
            "high": max(xs, key=lambda d: d["delta"]),
        }
        for label in ("low", "high"):
            check(h, result[h][label], data)
    return result


def summary(result):
    """Keep detailed state and individual streams in the local replay workspace."""
    clean = json.loads(encode(result))
    for h in HEROES:
        for sign in ("high", "low"):
            r = clean[h][sign]
            r["size"] = sum(n for _, _, n in r.pop("deck"))
            r.pop("relics")
            for action in r["menu"]:
                action.pop("utility")
    return clean


if __name__ == "__main__":
    raw = report()
    (BASE / "cases-full.json").write_text(encode(raw))
    OUT.write_text(encode(summary(raw)) + "\n")
