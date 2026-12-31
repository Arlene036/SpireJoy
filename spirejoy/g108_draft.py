"""Second-act first eligible menus. Switch the graph once and fix all later decisions to one policy."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g100_bank as bank
from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g108_eval import file, read
from g108_play import BASE, settings, stamp
from v8_collect import digest

DIR = BASE / "menus"
INDEX = DIR / "inputs.json"
REPS = 3


def eligible(r):
    for a, _, opts, _, i in r["picks"]:
        if (
            a == 2
            and len(opts) >= 3
            and sum(k == 18 for k, _ in opts) == 1
            and all(k in (17, 18) for k, _ in opts)
        ):
            return i
    return None


def recover(r):
    h, s = r["hero"], r["opening"]
    j = eligible(r)
    c, e = settings("control", h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if (
        g["picks"] != r["picks"]
        or g["kg"] != r["context57"]
        or g["retry"]
        or g["practice"]
        or g["restart62"]
    ):
        raise ValueError("control replay")
    (context,) = [x for x in g["kg"] if x[0] == j]
    return [h, s, g["trace54"][:j], context[4]]


def inputs(n):
    DIR.mkdir(exist_ok=True)
    rows = read("control")
    eligible_runs = [r for h in HEROES for r in rows[h] if eligible(r) is not None]
    pairs = [(r["hero"], r["opening"]) for r in eligible_runs]
    if len(pairs) != len(set(pairs)):
        raise ValueError("duplicate opening")
    sig = digest(file("control"))
    if INDEX.exists():
        obj = json.loads(INDEX.read_text())
        if obj["source"] != sig or [(h, s) for h, s, *_ in obj["tasks"]] != pairs:
            raise ValueError("changed control")
        return obj["tasks"]
    with ThreadPoolExecutor(n) as pool:
        result = list(pool.map(recover, eligible_runs))
    INDEX.write_text(encode({"source": sig, "tasks": result}))
    print("roots", len(result), flush=True)
    return result


def menu_path(job):
    _, hero, start, act, kind, cut = job
    return DIR / f"{hero}-{start}-{act}-{kind}-{len(cut)}.npz"


def collect(task):
    h, s, cut, x = task
    job = ("draft", h, s, 2, 10, cut)
    path = bank.path(job)
    marker = path.with_suffix(".proof")
    if marker.exists():
        if digest(path) != marker.read_text():
            raise ValueError("cached observation changed")
    else:
        marker.write_text(bank.collect(job))
    with np.load(path, allow_pickle=False) as z:
        row = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
    row["edge"] = np.array(x)
    if row["returns"].shape != (REPS, len(x), 7) or row["index"] != len(cut):
        raise ValueError("incomplete menu")
    return h, row


def summary(rows, dist):
    a = np.stack([r["returns"][:, :, 6].all() for r in rows])
    out = {
        "roots": len(rows),
        "censored": int((~a).sum()),
        "branches": sum(r["n_classes"] for r in rows) * REPS,
    }
    if not a.any():
        raise ValueError("empty panel")
    results = [r["returns"][:, :, :6].mean(0) for i, r in enumerate(rows) if a[i]]
    probs = {k: [p for i, p in enumerate(v) if a[i]] for k, v in dist.items()}
    out["different_clear3"] = sum(int(np.ptp(y[:, 4]) > 0) for y in results)
    for k, l in [("full", "off"), ("boost", "full")]:
        diffs = []
        top = []
        tv = []
        for u, v, y in zip(probs[k], probs[l], results, strict=True):
            diffs.append((u - v) @ y)
            tv.append(float(abs(u - v).sum() / 2))
            if u.argmax() != v.argmax():
                top.append(y[u.argmax()] - y[v.argmax()])

        def metrics(z):
            return {
                key: paired(x)
                for key, x in zip(bank.FIELDS[:-1], np.array(z).T, strict=True)
            }

        out[k + "-" + l] = {
            "flips": len(top),
            "tv": paired(tv),
            "effect": metrics(diffs),
            "flipped_top": metrics(top) if top else None,
        }
    return out


def main(n):
    tasks = inputs(n)
    path = DIR / "policy.json"
    lock = encode(
        {
            "inputs": digest(INDEX),
            "actor": stamp("full"),
            "code": digest(Path("g100_bank.py")),
            "reps": REPS,
        }
    )
    if path.exists() and path.read_text() != lock:
        raise ValueError("different continuation")
    path.write_text(lock)
    with (
        patch.multiple(
            bank,
            FOLDER=DIR,
            path=menu_path,
            REPS=REPS,
            settings=lambda _, *args: settings("full", *args),
        ),
        ThreadPoolExecutor(n) as pool,
    ):
        data = []
        for j, record in enumerate(pool.map(collect, tasks), 1):
            data.append(record)
            if j % 32 == 0:
                print(j, len(tasks), flush=True)
    import torch

    from g26_model import batch
    from g69_policy import policy
    from g76_train import read_net
    from g108_play import ARMS, folder

    torch.set_num_threads(1)
    out = {
        "source": digest(Path(__file__)),
        "panel": digest(path),
        "selection": digest(file("control")),
        "actors": {k: stamp(k) for k in ("full", "off", "boost")},
        "heroes": {},
    }
    with torch.no_grad():
        net = read_net(folder(ARMS["full"]))
        for h in HEROES:
            rows = [r for hero, r in data if h == hero]
            b, e, z, mask = batch(rows)
            dist = {}
            for k in ("off", "full", "boost"):
                logits, _ = policy(net, b, e * ARMS[k].graph, "split")
                if k == "full":
                    err = (logits[mask] - z[mask]).abs().max().item()
                    if err > 5e-4:
                        raise ValueError(("root drift", err))
                p = logits.masked_fill(~mask, -1e7).softmax(1)
                dist[k] = [
                    v[: r["n_classes"]].double().numpy()
                    for r, v in zip(rows, p, strict=True)
                ]
            for xs, r in zip(zip(*dist.values(), strict=True), rows, strict=True):
                if np.ptp(np.array(xs)[:, r["cls_kind"] == 18]) > 2e-6:
                    raise ValueError("gate changed")
            out["heroes"][h] = summary(rows, dist) | {"max_error": err}
    Path("results/graph108-draft.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "prefix":
        inputs(int(sys.argv[2]))
    else:
        main(int(sys.argv[1]))
