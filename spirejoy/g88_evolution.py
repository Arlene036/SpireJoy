"""Read learned preferences over time with public search removed at the tested action."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import encode
from g65_panel import paired
from g81_gate import predict
from g83_train import SAVES, read_net
from g88_fights import PANEL, ROOT
from g88_play import NEW, home
from v8_collect import digest


def read():
    data = []
    strata = []
    groups = json.loads(PANEL.read_text())["heroes"]
    for hero, acts in groups.items():
        for act, record in acts.items():
            for m in record["valid"]:
                p = ROOT / m["file"]
                if digest(p) != m["hash"]:
                    raise ValueError("corrupt probe")
                with np.load(p, allow_pickle=False) as z:
                    r = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
                r["edge"] = np.zeros_like(r["edge"])
                y = r.pop("returns").mean(0)
                data.append((y, r))
                strata.append(hero + "/" + act)
    return data, np.asarray(strata)


def score(net, data):
    out = []
    for p, (y, _) in zip(predict(net, data), data, strict=True):
        if not np.isclose(p.sum(), 1):
            raise ValueError("probability mismatch")
        shift = p - 1 / len(p)
        out.append([float(shift @ y[:, 0]), float(shift @ (y[:, 1] + y[:, -1]) / 2)])
    return np.asarray(out)


def run(steps=SAVES):
    torch.set_num_threads(1)
    data, strata = read()
    raw = {}
    records = {}
    for k in NEW:
        raw[k] = {}
        records[k] = {}
        for i in steps:
            folder = home(k) / f"step{i}"
            raw[k][i] = score(read_net(folder), data)
            records[k][i] = digest(folder / "scratch.pt")
    if not all(
        np.array_equal(raw[k][0], raw["full"][0]) for k in NEW
    ) or not np.array_equal(raw["full"][64], raw["dense"][64]):
        raise ValueError("unmatched starting point")
    post = home("full") / "post"
    after = score(read_net(post), data)
    result = {}
    for key in ["all", *sorted(set(strata))]:
        sel = strata == key if key != "all" else np.ones(len(data), dtype=bool)

        def stats(diff, mask=sel):
            return {"clear": paired(diff[mask, 0]), "terminal": paired(diff[mask, 1])}

        result[key] = {
            "n": int(sel.sum()),
            "relative_to_uniform": {
                k: {i: stats(v) for i, v in xs.items()} for k, xs in raw.items()
            },
            "change_from_pretrain": {
                k: stats(xs[steps[-1]] - xs[64]) for k, xs in raw.items()
            },
            "practice_effect": stats(after - raw["full"][64]),
            "after_practice": stats(raw["full"][steps[-1]] - after),
            "full_dense": stats(raw["full"][steps[-1]] - raw["dense"][steps[-1]]),
        }
    return {
        "source": digest(Path(__file__)),
        "panel": digest(PANEL),
        "actors": records,
        "post": digest(post / "scratch.pt"),
        "strata": result,
    }


if __name__ == "__main__":
    Path("results/graph88-evolution.json").write_text(encode(run()) + "\n")
