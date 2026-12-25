"""Extract read-only decision panels; holdout returns never enter optimization."""

import gzip
import json
from pathlib import Path

import numpy as np

from g7_probe import network
from g15_probe import fixed, inputs
from g21_collect import BASE, HOLD, OUT, ROLES, digest, pin
from g21_data import receipt, validate
from g21_fit import readstate
from g21_readout import CACHE, freeze, prepare_route, readout
from g21_run import relation
from v9_data import decode


def held():
    labels = json.loads((OUT / "base" / "labels.json").read_text())
    meta, menus, groups, stats = [], [], [], []
    for h in ROLES:
        for s in HOLD:
            key = f"{h}-{s}"
            rp = OUT / "base" / key
            label = labels[key]
            if [digest(rp.with_suffix(ext)) for ext in (".gz", ".bin")] != label[
                "files"
            ][:2]:
                raise ValueError("holdout changed")
            with gzip.open(rp.with_suffix(".gz")) as f:
                g = json.loads(f.readline())
            raw = {
                t["index"]: t
                for t in decode(rp.with_suffix(".bin"))
                if t["dtype"] == 10
            }
            seen = set()
            for p, q in zip(g["picks"], g["kg"], strict=True):
                i = p[-1]
                if str(i) not in label["roots"]:
                    continue
                if i != q[0] or str(i) in seen or p[3] != raw[i]["a"]:
                    raise ValueError("shifted holdout")
                seen.add(str(i))
                meta.append((raw[i], np.zeros_like(raw[i]["logits"])))
                menus.append((q[1], p[2], p[0]))
                groups.append((h, s))
                stats.append(
                    (
                        np.asarray(q[3]),
                        np.asarray(q[5]),
                        np.asarray(label["roots"][str(i)])[:, :, [0, 2]],
                    )
                )
            if seen != set(label["roots"]):
                raise ValueError("incomplete holdout")
    return meta, menus, groups, stats


def panel(name):
    import torch

    if name == "hold":
        meta, menus, groups, stats = held()
    else:
        rows = list(fixed())
        meta = [(r, x) for h, s, f, r, d, x in rows]
        menus = [(d, r["opts"], r["act"]) for h, s, f, r, d, x in rows]
        groups = [(h, s) for h, s, *_ in rows]
        with np.load(OUT / "initial" / "fixed.npz") as z:
            stats = list(zip(z["softOff"], z["soft"], strict=True))
    net = network(BASE)[0]
    route = prepare_route(net, readstate(BASE), relation("soft"))
    batches = []
    with torch.no_grad():
        for b in inputs(meta, menus)[0]:
            item = freeze(net, b, route(b))
            raw, scores = readout(item, net.draft_out.weight, greedy=name == "fixed")
            item["indices"] = list(map(int, b["ids"]))
            for r, j in enumerate(item["indices"]):
                n = len(menus[j][1])
                for col, z in enumerate([raw, scores]):
                    np.testing.assert_allclose(
                        z[r, :n].numpy() * 1.5, stats[j][col], atol=0.0005, rtol=0
                    )
            batches.append(item)
    bundle = {"values": batches, "groups": [(h, int(s)) for h, s in groups]}
    if name == "hold":
        bundle["outcomes"] = [torch.as_tensor(t[2]) for t in stats]
    return bundle


def spec(name):
    validate("base")
    return {
        "actor": digest(OUT / "initial" / "fixed.npz"),
        "code": digest(Path(__file__)),
        "cache": digest(Path("g21_readout.py")),
        "holdout": digest(receipt("base")),
        "panel": name,
    }


def load_panel(name):
    import torch

    path = CACHE / (name + ".pt")
    if json.loads(path.with_suffix(".json").read_text()) != {
        **spec(name),
        "values": digest(path),
    }:
        raise ValueError("holdout cache drift")
    return torch.load(path, weights_only=True, map_location="cpu")


def main():
    import torch

    torch.set_num_threads(1)
    CACHE.mkdir(exist_ok=True, parents=True)
    for name in ("hold", "fixed"):
        path = CACHE / (name + ".pt")
        if not path.with_suffix(".json").exists():
            setup = spec(name)
            tmp = path.with_suffix(".tmp")
            torch.save(panel(name), tmp)
            tmp.replace(path)
            pin(path.with_suffix(".json"), {**setup, "values": digest(path)})
        print(name, len(load_panel(name)["groups"]), flush=True)


if __name__ == "__main__":
    main()
