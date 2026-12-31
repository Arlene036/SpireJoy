"""Check whether fork-based recommendations on two streams transfer to a third."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g26_eval import encode
from g65_panel import paired
from g100_bank import FIELDS
from g102_bank import INDEX as COMBAT
from g102_bank import read
from g108_draft import INDEX, menu_path
from v8_collect import digest

TYPES = ("terminal", "next", "progress", "progress_quality")


def leave_one_out(y):
    if (
        y.ndim != 3
        or y.shape[0] != 3
        or y.shape[1] < 2
        or y.shape[2] != len(FIELDS)
        or not (y[:, :, 6] == 1).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid fork labels")
    win, joy, first, second, third, quality, _ = np.moveaxis(y, 2, 0)
    progress = (first + second + third) / 3
    signal = np.stack(
        (win + joy, first, progress, progress * (0.5 + 0.5 * quality)), axis=-1
    )
    deltas = []
    for omit, row in enumerate(y):
        z = np.delete(signal, omit, axis=0).mean(0)
        best = z >= z.max(0) - 1e-7
        p = best / best.sum(0)
        deltas.append(p.T @ row[:, :6] - row[:, :6].mean(0))
    return np.mean(deltas, axis=0)


def summarize(data):
    keep = [leave_one_out(x) for x in data if (x[:, :, 6] == 1).all()]
    if not keep:
        raise ValueError("no valid tests")
    out = {"roots": len(data), "valid": len(keep)}
    for key, v in zip(TYPES, np.moveaxis(keep, 1, 0), strict=True):
        out[key] = {
            "uniform": {k: paired(x) for k, x in zip(FIELDS[:-1], v.T, strict=True)},
            "terminal": {
                k: paired(x)
                for k, x in zip(
                    FIELDS[:-1], (v - np.array(keep)[:, 0, :]).T, strict=True
                )
            },
        }
    return out


def main():
    out = {
        "source": digest(Path(__file__)),
        "combat_index": digest(COMBAT),
        "draft_index": digest(INDEX),
        "draft_result": digest(Path("results/graph108-draft.json")),
    }
    groups = defaultdict(list)
    for r in read():
        groups["combat", r["hero"]].append(r["returns"])
    for h, s, cut, _ in json.loads(INDEX.read_text())["tasks"]:
        p = menu_path(("draft", h, s, 2, 10, cut))
        if digest(p) != p.with_suffix(".proof").read_text():
            raise ValueError("panel changed")
        with np.load(p, allow_pickle=False) as obs:
            groups["draft", h].append(obs["returns"])
    out["groups"] = {k + "_" + h: summarize(v) for (k, h), v in groups.items()}
    Path("results/graph108-signal.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
