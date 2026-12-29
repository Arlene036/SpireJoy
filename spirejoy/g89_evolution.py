"""Read learned preferences over time with public search removed at the tested action."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import encode
from g65_panel import paired
from g83_train import SAVES, read_net
from g88_evolution import read, score
from g88_fights import PANEL
from g89_play import KEYS as ACTORS
from g89_play import NEW, home
from g89_report import rows
from v8_collect import digest


def tutor(arm):
    history = rows(arm)[64:]
    out = []
    for j in range(0, 64, 16):
        group = history[j : j + 16]
        sums = {
            k: sum(q["transfer"][k] for q in group)
            for k in ("raw", "assisted", "eligible", "pairs_raw")
        }
        loss = [x["transfer"]["loss"] for x in group]
        out.append(
            {
                **sums,
                "through": 80 + j,
                "kl": np.mean(loss, axis=0).tolist(),
                "raw_share": sums["raw"] / (sums["assisted"] + sums["raw"]),
            }
        )
    return out


def run(steps=SAVES):
    torch.set_num_threads(1)
    data, strata = read()
    raw = {}
    records = {}
    for k in ACTORS:
        raw[k] = {}
        records[k] = {}
        for i in steps:
            folder = home(k) / f"step{i}"
            raw[k][i] = score(read_net(folder), data)
            records[k][i] = digest(folder / "scratch.pt")
    if not all(
        np.array_equal(raw[k][0], raw["full"][0]) for k in ACTORS
    ) or not np.array_equal(raw["full"][64], raw["dense"][64]):
        raise ValueError("unmatched starting point")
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
            "self_dense": stats(raw["self"][steps[-1]] - raw["dense"][steps[-1]]),
            "fade_self": stats(raw["fade"][steps[-1]] - raw["self"][steps[-1]]),
            "full_fade": stats(raw["full"][steps[-1]] - raw["fade"][steps[-1]]),
            "full_dense": stats(raw["full"][steps[-1]] - raw["dense"][steps[-1]]),
        }
    return {
        "source": digest(Path(__file__)),
        "panel": digest(PANEL),
        "actors": records,
        "distillation": {k: tutor(k) for k in NEW},
        "strata": result,
    }


if __name__ == "__main__":
    Path("results/graph89-evolution.json").write_text(encode(run()) + "\n")
